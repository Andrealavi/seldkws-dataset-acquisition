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

# Recorder start latency: the WAV starts up to this long after START, so the
# recorder is stopped this much later to never leave a WAV short. The extra
# samples are trimmed after the download.
STOP_PADDING_S = 0.1

# How to clear the SD card after a rejected or unknown file on it.
WIPE_HINT = ("wipe the card with 'python -m recording_pipeline.auralis wipe' (every finished "
             "recording is already downloaded)")


def configure_rate(recorder, rate_hz: int) -> None:
    """Set the recorder's sample rate if it differs."""
    if recorder.get_sample_rate() == rate_hz:
        return

    acknowledged = recorder.set_sample_rate(rate_hz)
    if acknowledged != rate_hz:
        raise PipelineError(f"the recorder acknowledged {acknowledged} Hz instead of "
                            f"{rate_hz} Hz; refusing to record")


def trim_wav(path: Path, frames: int) -> None:
    """Cut a WAV down to its first `frames` frames.

    Takes run STOP_PADDING_S longer than planned to cover the recorder's start
    delay; this removes the extra samples at the end.
    """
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
        self.in_take = False          # True while a take is recorded and downloaded
        self._current = None          # ID of the recording being handled, for the log

    def run(self) -> bool:
        """Record all unfinished recordings. Return True if the whole plan is finished."""
        try:
            # The recorder last: it serves one client, so it stays free until the
            # rotation and the speakers are ready.
            with connected(self.rotation, *self.speakers.values()), self.recorder:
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

        if all(self.storage.is_finished(recording)
               for _, _, recording in iter_recordings(self.plan)):
            self.storage.log_event("session_complete")
            log.info("All recordings are finished.")

            return True

        self.storage.log_event("session_stopped", recording_id=self._current)
        log.info("Session stopped on request; rerun the same command to resume.")

        return False

    def run_block(self, block: dict) -> None:
        """Ask for the block's physical setup, then record the block."""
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

        # The connection sat idle while the setup was changed, and the laptop may
        # have changed Wi-Fi network meanwhile: start from a fresh one.
        log.info("reconnecting to the recorder")
        self.recorder.__exit__(None, None, None)
        self.recorder.__enter__()

        log.info("Recording %s", description)

        for angle in block["angles"]:
            todo = [r for r in angle["recordings"] if not self.storage.is_finished(r)]

            if not todo:
                continue

            self.rotation.set_angle(angle["speaker_a_doa_deg"])

            for recording in todo:
                if self.stop_requested:
                    return

                # A first Ctrl-C waits for the take to finish (see __main__).
                self.in_take = True
                try:
                    self.record(recording)
                    self.download(recording)
                finally:
                    self.in_take = False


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
        # The log keeps the rejection, so recovery never downloads that file again.
        if wav.samplerate != rate:
            self._reject(recording, path, f"recorded at {wav.samplerate} Hz, the plan "
                                          f"requires {rate} Hz")

        if wav.frames < planned_frames:
            self._reject(recording, path, f"{wav.frames} frames, fewer than the planned "
                                          f"{planned_frames}: the recorder started later than "
                                          f"STOP_PADDING_S ({STOP_PADDING_S * 1e3:.0f} ms) covers")

        if wav.frames > planned_frames:   # the normal case, thanks to STOP_PADDING_S
            trim_wav(path, planned_frames)
            wav = sf.info(str(path))

        self.storage.save_metadata(recording, wav)


    def _reject(self, recording: dict, path: Path, reason: str) -> None:
        path.unlink()
        self.storage.log_event("rejected", recording_id=recording["id"], reason=reason)

        raise PipelineError(f"{recording['filename']} rejected: {reason}; {WIPE_HINT} "
                            "and rerun to record it again")

    def recover(self) -> None:
        """Clean up after an interrupted session."""
        on_card = {remote.name.upper() for remote in self.recorder.list_files()}   # FAT: any case
        completed_takes = self.storage.recorded_ids()
        rejected = self.storage.rejected_ids()

        to_finish = []
        to_download = []
        problems = []

        for _, _, recording in iter_recordings(self.plan):
            if self.storage.is_finished(recording):
                continue

            if self.storage.wav_path(recording).is_file():
                to_finish.append(recording)

            elif recording["filename"].upper() in on_card:
                if recording["id"] in rejected:
                    problems.append(
                        f"{recording['filename']} on the SD card was already rejected "
                        f"({rejected[recording['id']]}); {WIPE_HINT} and rerun to record "
                        "it again")
                elif recording["id"] in completed_takes:
                    to_download.append(recording)
                else:
                    problems.append(
                        f"{recording['filename']} is on the SD card but this dataset never "
                        "completed that take (an interrupted take, or a file from another "
                        f"session); {WIPE_HINT} and rerun")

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

