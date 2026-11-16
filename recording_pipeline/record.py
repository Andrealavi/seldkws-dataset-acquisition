"""Run a recording plan."""

import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

import soundfile as sf

from .errors import PipelineError
from .plan import iter_recordings
from .storage import Storage

log = logging.getLogger(__name__)

# Extra time before STOP. The WAV starts a few ms after START (about 8 ms in
# the pilot), so stopping on time would leave it short. It is trimmed later.
STOP_PADDING_S = 0.010


def configure_rate(recorder, rate_hz: int) -> None:
    """Set the recorder's sample rate if it differs."""
    if recorder.get_sample_rate() == rate_hz:
        return

    acknowledged = recorder.set_sample_rate(rate_hz)
    if acknowledged != rate_hz:
        raise PipelineError(f"the recorder acknowledged {acknowledged} Hz instead of "
                            f"{rate_hz} Hz; refusing to record")


def trim_wav(path: Path, frames: int) -> None:
    """Trims the ending part of a WAV file so that it fits the given time
    window. This is needed because the recording platform has some delay (~8ms)
    therefore recordings are 10 ms longer. This function makes sure that at the
    end the recordings are of the correct duration in seconds."""
    info = sf.info(str(path))
    data, rate = sf.read(str(path), frames=frames, dtype="float64", always_2d=True)

    # Write a temporary file, then rename it.
    temporary = path.with_name(path.name + ".trim.part")
    sf.write(str(temporary), data, rate, subtype=info.subtype, format=info.format)
    os.replace(temporary, path)


@contextmanager
def connected(*devices):
    """Connect all devices; on exit, close the ones that connected."""
    opened = []
    try:
        for device in devices:
            device.connect()
            opened.append(device)
        yield
    finally:
        for device in reversed(opened):
            try:
                device.close()
            except Exception as exc:   # never hide the error that ended the session
                log.warning("closing a device failed: %s", exc)


class RecordingSession:
    def __init__(self, storage: Storage, rotation, recorder, speakers: dict,
                 playback_latency_s: float) -> None:
        self.storage = storage
        self.plan = storage.plan
        self.rotation = rotation
        self.recorder = recorder
        self.speakers = speakers

        # Each sound is played before than the actual onset to take speakers'
        # latency into account.
        self.playback_latency_s = playback_latency_s
        start_margin_s = self.plan["timing"]["start_margin_s"]

        if start_margin_s < playback_latency_s:
            raise PipelineError(
                f"the plan's onsets may start {start_margin_s} s into a recording, earlier "
                f"than the playback latency ({playback_latency_s} s) can compensate; "
                f"create a new plan with timing.start_margin_s >= {playback_latency_s}")

        self.stop_requested = False   # set by the Ctrl-C handler: stop after this recording
        self._current = None          # ID of the recording being handled, for the log

    def run(self) -> bool:
        """Record all unfinished recordings. Return True if the whole plan is finished."""
        try:
            with self.recorder, connected(self.rotation, *self.speakers.values()):
                if self.recorder.status().recording:
                    raise PipelineError("the recorder is already recording; stop it manually "
                                        "and check its SD card before resuming")

                configure_rate(self.recorder, self.plan["sample_rate_hz"])

                self.recover()

                self.storage.log_event("session_start", plan_id=self.plan["plan_id"],
                                       playback_latency_s=self.playback_latency_s)

                for block in self.plan["blocks"]:
                    if self.stop_requested:
                        break

                    self.run_block(block)

        except BaseException as exc:   # also Ctrl-C, which is not an Exception
            kind = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failure"
            log.error("%s at recording %s: %s", kind, self._current, exc)

            self.storage.log_event(kind, recording_id=self._current,
                                   error=f"{type(exc).__name__}: {exc}")

            raise

        all_recordings = [recording for _, _, recording in iter_recordings(self.plan)]

        if all(self.storage.is_finished(recording) for recording in all_recordings):
            self.storage.log_event("session_complete")
            log.info("All recordings are finished.")

            return True

        self.storage.log_event("session_stopped", recording_id=self._current)
        log.info("Session stopped on request; rerun the same command to resume.")

        return False

    def run_block(self, block: dict) -> None:
        """Notify that the physical setup has to be changed for the next block
        and then start recorrding the block."""
        block_recordings = [r for angle in block["angles"] for r in angle["recordings"]]

        if all(self.storage.is_finished(recording) for recording in block_recordings):
            return

        setup = block["setup"]
        description = (f"{block['block_id']}: room {setup['room']}, "
                       f"microphone height {setup['microphone_height_m']} m, "
                       f"both speakers at {setup['speaker_distance_m']} m distance "
                       f"and {setup['speaker_height_m']} m height")

        self.rotation.set_angle(0)

        input(f"\nNext setup -> {description}.\n"
              "Place speaker A at DOA 0 deg and speaker B opposite it (180 deg), "
              "then press Enter... ")

        log.info("Recording %s", description)

        for angle in block["angles"]:
            todo = [r for r in angle["recordings"] if not self.storage.is_finished(r)]

            if not todo:
                continue

            self.rotation.set_angle(angle["speaker_a_doa_deg"])

            for recording in todo:
                if self.stop_requested:
                    return

                self.record(recording)
                self.download(recording)


    def record(self, recording: dict) -> None:
        """Record one clip."""
        self._current = recording["id"]
        events = sorted(recording["events"], key=lambda event: event["onset_s"])

        # Load every clip before START, so decoding never delays playback.
        for event in events:
            source = Path(self.plan["source_roots"][event["dataset"]]) / event["file"]
            self.speakers[event["speaker"]].prepare(source)

        self.storage.log_event("attempt", recording_id=recording["id"])
        self.recorder.start(recording["filename"])
        start = time.monotonic()

        try:
            # play() returns at once, so the clips can overlap.
            for event in events:
                self._sleep_until(start + event["onset_s"] - self.playback_latency_s)
                self.speakers[event["speaker"]].play()

            self._sleep_until(start + self.plan["recording_duration_s"] + STOP_PADDING_S)
        except BaseException:
            # Stop the broken take once; a failed STOP is never repeated.
            # Recovery will refuse its file on the SD card.
            try:
                self.recorder.stop()
            except Exception as exc:
                log.warning("could not stop the recorder: %s", exc)
            raise

        self.recorder.stop()

        # This log line marks the take as complete; recovery relies on it.
        self.storage.log_event("recorded", recording_id=recording["id"])

        for speaker in self.speakers.values():
            speaker.stop()

    @staticmethod
    def _sleep_until(deadline: float) -> None:
        time.sleep(max(0.0, deadline - time.monotonic()))

    def download(self, recording: dict) -> None:
        self._current = recording["id"]
        self.recorder.download(self.storage.recordings_dir, recording["filename"],
                               show_progress=False)

        self.finish(recording)

    def finish(self, recording: dict) -> None:
        """Check a downloaded WAV, trim it to the planned length and write its metadata."""
        path = self.storage.wav_path(recording)
        wav = sf.info(str(path))
        rate = self.plan["sample_rate_hz"]
        planned_frames = round(self.plan["recording_duration_s"] * rate)

        # A WAV in recordings/ counts as downloaded, so a rejected one is deleted.
        if wav.samplerate != rate:
            path.unlink()
            raise PipelineError(f"{recording['filename']} was recorded at {wav.samplerate} Hz, "
                                f"the plan requires {rate} Hz; delete it from the SD card "
                                "and rerun to record it again")

        if wav.frames < planned_frames:
            path.unlink()
            raise PipelineError(f"{recording['filename']} has {wav.frames} frames, fewer than "
                                f"the planned {planned_frames}: the recorder started later than "
                                f"STOP_PADDING_S ({STOP_PADDING_S * 1e3:.0f} ms) covers. Increase "
                                "it, delete the file from the SD card and rerun")

        if wav.frames > planned_frames:   # the normal case, thanks to STOP_PADDING_S
            trim_wav(path, planned_frames)
            wav = sf.info(str(path))

        self.storage.save_metadata(recording, wav)


    def recover(self) -> None:
        """Clean up after an interrupted session."""
        on_card = {remote.name.upper() for remote in self.recorder.list_files()}   # FAT: any case
        completed_takes = self.storage.recorded_ids()

        to_finish = []
        to_download = []
        problems = []

        for _, _, recording in iter_recordings(self.plan):
            if self.storage.is_finished(recording):
                continue

            if self.storage.wav_path(recording).is_file():
                to_finish.append(recording)

            elif recording["filename"].upper() in on_card:
                if recording["id"] in completed_takes:
                    to_download.append(recording)
                else:
                    problems.append(
                        f"{recording['filename']} is on the SD card but this dataset never "
                        "completed that take (an interrupted take, or a file from another "
                        "session); delete it from the card, e.g. with "
                        "'python -m recording_pipeline.auralis wipe' (every finished "
                        "recording is already downloaded), and rerun")

        # Save complete takes first, so clearing the card later loses nothing.
        for recording in to_finish:
            log.info("recovery: finishing %s", recording["id"])
            self._current = recording["id"]
            self.finish(recording)

        for recording in to_download:
            log.info("recovery: downloading %s from the SD card", recording["id"])
            self.download(recording)

        if to_finish or to_download:
            self.storage.log_event("recovered",
                                   finished=[r["id"] for r in to_finish],
                                   downloaded=[r["id"] for r in to_download])

        if problems:
            raise PipelineError("cannot resume safely:\n  " + "\n  ".join(problems))

