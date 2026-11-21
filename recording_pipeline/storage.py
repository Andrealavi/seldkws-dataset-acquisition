"""Manages the files created during the dataset recording.

The generated dataset folder will contain the following components:

    dataset/
      recording_plan.json    copy of the plan
      recording_log.jsonl    log of attempts, completed takes and failures
      recordings/R00001.WAV  downloaded WAVs, trimmed to the planned length
      metadata/R00001.json   labels and WAV info; written last
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .errors import PipelineError
from .plan import iter_recordings


class Storage:
    def __init__(self, dataset_dir: Path, plan_path: Path) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.recordings_dir = self.dataset_dir / "recordings"
        self.metadata_dir = self.dataset_dir / "metadata"
        self.log_path = self.dataset_dir / "recording_log.jsonl"

        try:
            content = Path(plan_path).read_bytes()
            self.plan = json.loads(content)
        except FileNotFoundError:
            raise PipelineError(f"recording plan not found: {plan_path}") from None
        except json.JSONDecodeError as exc:
            raise PipelineError(f"{plan_path} is not valid JSON: {exc}") from None

        stored_plan = self.dataset_dir / "recording_plan.json"

        if not stored_plan.exists():
            self.dataset_dir.mkdir(parents=True, exist_ok=True)
            stored_plan.write_bytes(content)
        elif stored_plan.read_bytes() != content:
            raise PipelineError(f"{stored_plan} holds a different plan than {plan_path}; "
                                "a dataset directory belongs to one plan")

        # Recording ID -> (block, angle) it belongs to.
        self.context = {recording["id"]: (block, angle)
                        for block, angle, recording in iter_recordings(self.plan)}

    def wav_path(self, recording: dict) -> Path:
        return self.recordings_dir / recording["filename"]

    def metadata_path(self, recording: dict) -> Path:
        return self.metadata_dir / f"{recording['id']}.json"

    def is_finished(self, recording: dict) -> bool:
        return self.metadata_path(recording).is_file()

    def save_metadata(self, recording: dict, wav, speaker_pair: str,
                      physical_speakers: dict) -> None:
        """Write the metadata of a checked recording (wav is its soundfile info).

        physical_speakers maps the plan's speakers ("a", "b") to the ones that played.
        """
        block, angle = self.context[recording["id"]]
        created_at = (datetime.now(timezone.utc)
                      .isoformat(timespec="milliseconds"))

        _write_json_atomically(self.metadata_path(recording), {
            "recording_id": recording["id"],
            "filename": recording["filename"],
            "plan_id": self.plan["plan_id"],
            "block_id": block["block_id"],
            "setup": block["setup"],
            "keyword_speaker": angle["keyword_speaker"],
            "target_doa_deg": angle["target_doa_deg"],
            "speaker_a_doa_deg": angle["speaker_a_doa_deg"],
            "speaker_pair": speaker_pair,
            "physical_speakers": physical_speakers,
            "keyword_class": recording["keyword_class"],
            "interference_enabled": recording["interference_enabled"],
            "sample_rate_hz": self.plan["sample_rate_hz"],
            "recording_duration_s": self.plan["recording_duration_s"],
            "timing": self.plan["timing"],
            "source_roots": self.plan["source_roots"],
            "events": recording["events"],
            "wav": {"channels": wav.channels, "frames": wav.frames, "duration_s": wav.duration},
            "created_at": created_at,
        })

    def log_event(self, kind: str, **fields) -> None:
        time = (datetime.now(timezone.utc)
                .isoformat(timespec="milliseconds"))
        entry = {"time": time, "event": kind, **fields}

        with self.log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")

    def _log_entries(self):
        if not self.log_path.exists():
            return

        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue   # a line cut short by a crash marks nothing

    def recorded_ids(self) -> set[str]:
        """IDs of the recordings whose take completed (STOP acknowledged)."""
        return {entry["recording_id"] for entry in self._log_entries()
                if entry.get("event") == "recorded"}

    def rejected_ids(self) -> dict[str, str]:
        """IDs whose latest take was downloaded but rejected, with the reason.

        That WAV is still on the SD card, so it must not be downloaded again.
        """
        rejected = {}
        for entry in self._log_entries():
            if entry.get("event") == "recorded":
                rejected.pop(entry["recording_id"], None)
            elif entry.get("event") == "rejected":
                rejected[entry["recording_id"]] = entry["reason"]

        return rejected


def _write_json_atomically(path: Path, data: dict) -> None:
    """Write a temporary file, then rename it: a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(path.name + ".tmp")

    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)

