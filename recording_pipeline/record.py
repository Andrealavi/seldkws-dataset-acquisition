"""Run a recording plan.

If the --four-speakers option is set, an additional pair of speakers is used.
Since having the two additional speakers C and D at the same direction as the
original two with just different distance and/or height might cause some
shadowing in the recordings, the two additional speakers are shifted by 90
degrees from the positions of the other two speakers.

More specifically the four speakers are placed around the recording platform
with the following angles:
    - A: 0 degree
    - B: 180 degree
    - C: 90 degree
    - D: 270 degree
"""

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

# When takes are downloaded: after each one, all at the end of their block, or
# never (they stay on the SD card: copy them by hand or rerun with another mode).
DOWNLOAD_MODES = ("take", "block", "none")

# How to clear the SD card after a rejected or unknown file on it.
WIPE_HINT = ("wipe the card with 'python -m recording_pipeline.auralis wipe' (every finished "
             "recording is already downloaded)")

# The pair used by the first and the second block of a group.
PAIRS = ("ab", "cd")

# Where each pair stands when the operator places it (servo at 0).
PAIR_POSITIONS = {
    "ab": "speakers A (DOA 0 deg) and B (180 deg)",
    "cd": "speakers C (DOA 90 deg) and D (270 deg)",
}


def servo_position(speaker_a_doa_deg: float, pair: str) -> tuple[float, dict]:
    """Return (servo angle, plan speaker -> physical speaker) for one angle of a block.

    The plan wants its speaker "a" at speaker_a_doa_deg (0-180) and "b" opposite.
    """
    if pair == "ab":
        return speaker_a_doa_deg, {"a": "a", "b": "b"}

    # C and D are turned by 90 deg. To keep the servo within [0, 180], C plays
    # the plan's "a" for DOAs from 90 to 180, and D plays it for DOAs below 90.
    if speaker_a_doa_deg >= 90:
        return speaker_a_doa_deg - 90, {"a": "c", "b": "d"}

    return speaker_a_doa_deg + 90, {"a": "d", "b": "c"}


def same_place(block: dict, other: dict) -> bool:
    """True if only the speakers move between the two blocks."""
    return (block["setup"]["room"] == other["setup"]["room"]
            and block["setup"]["microphone_height_m"] == other["setup"]["microphone_height_m"])


def configure_rate(recorder, rate_hz: int) -> None:
    """Set the recorder's sample rate if it differs."""
    if recorder.get_sample_rate() == rate_hz:
        return

    acknowledged = recorder.set_sample_rate(rate_hz)
    if acknowledged != rate_hz:
        raise PipelineError(f"the recorder acknowledged {acknowledged} Hz instead of "
                            f"{rate_hz} Hz; refusing to record")


def trim_wav(path: Path, frames: int) -> None:
    """Cut a 16-bit PCM WAV down to its first frames frames.

    Takes run STOP_PADDING_S longer than planned to cover the recorder's start
    delay; this removes the extra samples at the end.
    """
    data, rate = sf.read(str(path), frames=frames, dtype="int16", always_2d=True)

    # Write a temporary file, then rename it.
    temporary = path.with_name(path.name + ".trim.part")
    sf.write(str(temporary), data, rate, subtype="PCM_16", format="WAV")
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
                 playback_latency_s: float, download_mode: str = "take") -> None:
        self.storage = storage
        self.download_mode = download_mode
        self.plan = storage.plan
        self.rotation = rotation
        self.recorder = recorder
        self.speakers = speakers
        self.four_speakers = len(speakers) == 4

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
        self._pending = []            # recorded, not yet downloaded (download mode "block")
        self._recorded = set()        # IDs with a complete, unrejected take (set in run)

        # The pair that plays each block.
        self.groups = self.block_groups()
        self.block_pairs = {block["block_id"]: pair
                            for group in self.groups
                            for block, pair in zip(group, PAIRS)}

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

                # Read once: the log is long, and record() keeps this up to date.
                self._recorded = (self.storage.recorded_ids()
                                  - set(self.storage.rejected_ids()))

                self.storage.log_event("session_start", plan_id=self.plan["plan_id"],
                                       playback_latency_s=self.playback_latency_s,
                                       four_speakers=self.four_speakers,
                                       speaker_volumes={name: speaker.volume for name, speaker
                                                        in self.speakers.items()},
                                       download_mode=self.download_mode)

                for group in self.groups:
                    if self.stop_requested:
                        break

                    self.run_group(group)

        except BaseException as exc:   # also Ctrl-C, which is not an Exception
            kind = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failure"
            log.error("%s at recording %s: %s", kind, self._current, exc)

            self.storage.log_event(kind, recording_id=self._current,
                                   error=f"{type(exc).__name__}: {exc}")

            raise

        unfinished = [recording for _, _, recording in iter_recordings(self.plan)
                      if not self.storage.is_finished(recording)]

        if not unfinished:
            self.storage.log_event("session_complete")
            log.info("All recordings are finished.")

            return True

        # Only download mode "none" leaves complete takes unfinished on the SD card.
        if (self.download_mode == "none"
                and all(recording["id"] in self._recorded for recording in unfinished)):
            self.storage.log_event("session_recorded", on_sd_card=len(unfinished))
            log.info("All recordings are taken; %d are only on the SD card. Copy them into "
                     "%s and rerun, or rerun with '--download take' to download them; either "
                     "way the rerun checks, trims and labels them.",
                     len(unfinished), self.storage.recordings_dir)

            return True

        self.storage.log_event("session_stopped", recording_id=self._current)
        log.info("Session stopped on request; rerun the same command to resume.")

        return False

    def block_groups(self) -> list[list[dict]]:
        """Split the blocks into groups, each recorded after one placement prompt.

        With four speakers, two consecutive blocks form a group if they share
        the room and the microphone height. Otherwise each block is a group.
        """
        blocks = self.plan["blocks"]

        if not self.four_speakers:
            return [[block] for block in blocks]

        groups = []
        i = 0
        while i < len(blocks):
            if i + 1 < len(blocks) and same_place(blocks[i], blocks[i + 1]):
                groups.append([blocks[i], blocks[i + 1]])
                i += 2
            else:
                groups.append([blocks[i]])
                i += 1

        return groups

    def block_finished(self, block: dict) -> bool:
        return all(self._done(recording)
                   for angle in block["angles"] for recording in angle["recordings"])

    def run_group(self, group: list[dict]) -> None:
        """Ask the operator to place the speakers for a group, then record its blocks."""
        todo = [block for block in group if not self.block_finished(block)]

        if not todo:
            return

        # The room and microphone height are the same for every block of a group.
        setup = todo[0]["setup"]
        lines = [f"\nNext setup -> room {setup['room']}, "
                 f"microphone height {setup['microphone_height_m']} m:"]

        for block in todo:
            pair = self.block_pairs[block["block_id"]]
            lines.append(f"  {block['block_id']}: {PAIR_POSITIONS[pair]} at "
                         f"{block['setup']['speaker_distance_m']} m distance and "
                         f"{block['setup']['speaker_height_m']} m height")

        self.rotation.set_angle(0)

        input("\n".join(lines) + "\nPlace the speakers, then press Enter... ")

        # The connection sat idle while the setup was changed, and the laptop may
        # have changed Wi-Fi network meanwhile: start from a fresh one.
        log.info("reconnecting to the recorder")
        self.recorder.__exit__(None, None, None)
        self.recorder.__enter__()

        for block in todo:
            if self.stop_requested:
                return

            self.run_block(block)

    def run_block(self, block: dict) -> None:
        """Record the unfinished recordings of a block."""
        pair = self.block_pairs[block["block_id"]]

        log.info("Recording %s with speakers %s", block["block_id"], pair.upper())
        self.storage.log_event("block_start", block_id=block["block_id"], speaker_pair=pair)

        # Also after a stop request. After an error the takes stay on the SD card
        # and the next run's recovery downloads them (unless download mode "none").
        self._record_block(block, pair)

        if self.download_mode == "block":
            self._download_pending()

    def _record_block(self, block: dict, pair: str) -> None:
        for angle in block["angles"]:
            todo = [r for r in angle["recordings"] if not self._done(r)]

            if not todo:
                continue

            servo_deg, _ = servo_position(angle["speaker_a_doa_deg"], pair)
            self.rotation.set_angle(servo_deg)   # speaker A's DOA is the servo angle

            for recording in todo:
                if self.stop_requested:
                    return

                # A first Ctrl-C waits for the take to finish (see __main__).
                self.in_take = True
                try:
                    self.record(recording)
                    if self.download_mode == "take":
                        self.download(recording)
                    elif self.download_mode == "block":
                        self._pending.append(recording)
                finally:
                    self.in_take = False

    def speakers_of(self, recording: dict) -> tuple[str, dict]:
        """Return (pair, plan speaker -> physical speaker) for a recording."""
        block, angle = self.storage.context[recording["id"]]
        pair = self.block_pairs[block["block_id"]]
        _, physical = servo_position(angle["speaker_a_doa_deg"], pair)

        return pair, physical

    def _done(self, recording: dict) -> bool:
        """Whether a recording needs no new take.

        True once it is finished, or, in download mode "none", once its take is
        complete and waits on the SD card.
        """
        if self.storage.is_finished(recording):
            return True

        return self.download_mode == "none" and recording["id"] in self._recorded

    def _download_pending(self) -> None:
        """Download the takes recorded since the last call (download mode "block")."""
        pending, self._pending = self._pending, []

        log.info("downloading %d recordings of the block", len(pending))

        # in_take: a first Ctrl-C stops after the current download, a second
        # aborts. Either way the rest stays on the SD card for recovery.
        self.in_take = True
        try:
            for index, recording in enumerate(pending, 1):
                if index > 1 and self.stop_requested:
                    log.info("%d recordings left on the SD card; the next run downloads them",
                             len(pending) - index + 1)
                    return

                log.info("downloading %s (%d/%d)", recording["id"], index, len(pending))
                self.download(recording)
        finally:
            self.in_take = False

    def record(self, recording: dict) -> None:
        """Record one clip."""
        self._current = recording["id"]
        events = sorted(recording["events"], key=lambda event: event["onset_s"])
        _, physical = self.speakers_of(recording)

        # Load every clip before START, so decoding never delays playback.
        for event in events:
            source = Path(self.plan["source_roots"][event["dataset"]]) / event["file"]
            self.speakers[physical[event["speaker"]]].prepare(source)

        self.storage.log_event("attempt", recording_id=recording["id"])

        try:
            self.recorder.start(recording["filename"])
            start = time.monotonic()

            # play() returns at once, so the clips can overlap.
            for event in events:
                self._sleep_until(start + event["onset_s"] - self.playback_latency_s)
                self.speakers[physical[event["speaker"]]].play()

            self._sleep_until(start + self.plan["recording_duration_s"] + STOP_PADDING_S)
        except BaseException:
            self._stop_after_failure()
            raise

        self.recorder.stop()

        # This log line marks the take as complete; recovery relies on it.
        self.storage.log_event("recorded", recording_id=recording["id"])
        self._recorded.add(recording["id"])

        for speaker in self.speakers.values():
            speaker.stop()

    def _stop_after_failure(self) -> None:
        """Make sure a broken take does not leave the recorder recording.

        The old connection may still hold a late reply (e.g. to a timed-out
        START), which a STOP on it would read as its own, so use a fresh one.
        STOP is sent at most once; recovery will refuse the take's file.
        """
        try:
            self.recorder.__exit__(None, None, None)
            self.recorder.__enter__()

            if self.recorder.status().recording:
                self.recorder.stop()

            if self.recorder.status().recording:
                log.error("the recorder is still recording; stop it manually")
        except Exception as exc:
            log.warning("could not stop the recorder (%s); check that it is not "
                        "still recording", exc)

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

        if wav.subtype != "PCM_16":
            self._reject(recording, path, f"subtype {wav.subtype}, the pipeline expects PCM_16")

        if wav.frames < planned_frames:
            self._reject(recording, path, f"{wav.frames} frames, fewer than the planned "
                                          f"{planned_frames}: the recorder started later than "
                                          f"STOP_PADDING_S ({STOP_PADDING_S * 1e3:.0f} ms) covers")

        if wav.frames > planned_frames:   # the normal case, thanks to STOP_PADDING_S
            trim_wav(path, planned_frames)
            wav = sf.info(str(path))

        pair, physical = self.speakers_of(recording)
        self.storage.save_metadata(recording, wav, pair, physical)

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

        # Download mode "none" leaves complete takes on the card. If a problem
        # needs the card wiped, though, they are downloaded first, so the wipe
        # loses nothing.
        if self.download_mode == "none" and to_download and not problems:
            log.info("recovery: %d complete takes stay on the SD card (download mode none)",
                     len(to_download))
            to_download = []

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

