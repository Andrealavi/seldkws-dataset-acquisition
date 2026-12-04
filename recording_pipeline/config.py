"""Load and validate config.json.

Every key is required, except those in OPTIONAL_KEYS. Unknown keys are rejected.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .auralis import SUPPORTED_SAMPLE_RATES
from .errors import PipelineError

TARGET_KEYWORDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
UNKNOWN = "unknown"
SILENCE = "silence"
KEYWORD_CLASSES = TARGET_KEYWORDS + (UNKNOWN, SILENCE)

MAX_PLAYBACK_LATENCY_S = 1.0

# The keys of every section.
SCHEMA = {
    "datasets": {"gsc_test_dir", "dcase_test_dir"},
    "recording": {"sample_rate_hz", "duration_s"},
    "experiment": {
        "plan_id",
        "rooms",
        "microphone_heights_m",
        "speaker_distances_m",
        "speaker_heights_m",
        "target_angles_deg",
        "keyword_classes",
        "interference_conditions",
    },
    "timing": {"start_margin_s", "end_margin_s"},
    "selection": {"random_seed"},
    "hardware": {"rotation", "recorder", "speakers"},
}

HARDWARE_SCHEMA = {
    "rotation": {"serial_port"},
    "recorder": {"host", "port"},
    "speakers": {"speaker_a_device", "speaker_b_device", "speaker_c_device", "speaker_d_device",
                 "device_name", "playback_rate_hz", "latency_s", "volume"},
}

# Keys that may be left out. Speakers C and D are needed only with --four-speakers.
OPTIONAL_KEYS = {"speaker_c_device", "speaker_d_device", "device_name", "volume"}


@dataclass(frozen=True)
class Config:
    # datasets
    gsc_test_dir: Path
    dcase_test_dir: Path

    # recording
    sample_rate_hz: int
    duration_s: float

    # experiment
    plan_id: str
    rooms: tuple[str, ...]
    microphone_heights_m: tuple[float, ...]
    speaker_distances_m: tuple[float, ...]
    speaker_heights_m: tuple[float, ...]
    target_angles_deg: tuple[int, ...]
    keyword_classes: tuple[str, ...]
    interference_conditions: tuple[bool, ...]

    # timing
    start_margin_s: float
    end_margin_s: float

    # selection
    random_seed: int

    # hardware
    serial_port: str
    recorder_host: str
    recorder_port: int
    speaker_devices: dict[str, int | str]   # {"a": ..., "b": ...}, plus "c" and "d" if set:
                                            # a device index or name
    speaker_device_name: str | None          # if set, the name every speaker device must have
    playback_rate_hz: int
    playback_latency_s: float
    speaker_volume: float | None             # if set, the macOS volume (0-1) of every speaker


def load_config(path: Path) -> Config:
    path = Path(path)

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PipelineError(f"configuration file not found: {path}")
    except json.JSONDecodeError as exc:
        raise PipelineError(f"{path} is not valid JSON: {exc}")

    return parse_config(raw, base_dir=path.resolve().parent)


def parse_config(raw: Any, base_dir: Path) -> Config:
    """Validate a decoded config. Relative paths are resolved against ``base_dir``."""
    _check_keys(raw, "configuration", set(SCHEMA))

    for section, keys in SCHEMA.items():
        _check_keys(raw[section], section, keys)

    for section, keys in HARDWARE_SCHEMA.items():
        _check_keys(raw["hardware"][section], f"hardware.{section}", keys)

    datasets = raw["datasets"]
    recording = raw["recording"]
    experiment = raw["experiment"]
    timing = raw["timing"]
    rotation = raw["hardware"]["rotation"]
    recorder = raw["hardware"]["recorder"]
    speakers = raw["hardware"]["speakers"]

    def experiment_list(key, check_item):
        return _list(experiment[key], f"experiment.{key}", check_item)

    # type(...) is int rather than isinstance: Python treats True and False as integers.
    sample_rate_hz = recording["sample_rate_hz"]
    if type(sample_rate_hz) is not int or sample_rate_hz not in SUPPORTED_SAMPLE_RATES:
        raise PipelineError(f"recording.sample_rate_hz must be one of the recorder's rates "
                            f"{SUPPORTED_SAMPLE_RATES}; got {sample_rate_hz!r}")

    # One spelling per direction: 360 or -60 would duplicate 0 and 300.
    target_angles_deg = experiment_list("target_angles_deg", _integer)
    if not all(0 <= angle < 360 for angle in target_angles_deg):
        raise PipelineError(f"experiment.target_angles_deg must be in [0, 360); "
                            f"got {list(target_angles_deg)}")

    # The reverse turn plays the keyword from speaker B, opposite every servo position.
    angle_set = set(target_angles_deg)
    missing = sorted({(angle + 180) % 360 for angle in angle_set} - angle_set)
    if missing:
        raise PipelineError(f"experiment.target_angles_deg must contain the opposite of every "
                            f"angle (the second turn records from speaker B); missing {missing}")

    keyword_classes = experiment_list("keyword_classes", _text)

    unknown = [keyword for keyword in keyword_classes if keyword not in KEYWORD_CLASSES]
    if unknown:
        raise PipelineError(f"experiment.keyword_classes: unknown keyword class {unknown}; "
                            f"allowed: {list(KEYWORD_CLASSES)}")

    # Checked before _list, whose duplicate check would merge 0 with false.
    conditions = experiment["interference_conditions"]
    if isinstance(conditions, list) and not all(type(c) is bool for c in conditions):
        raise PipelineError("experiment.interference_conditions must be true or false")

    interference_conditions = experiment_list("interference_conditions", lambda value, name: value)

    random_seed = raw["selection"]["random_seed"]
    if type(random_seed) is not int:
        raise PipelineError(f"selection.random_seed must be an integer; got {random_seed!r}")

    # Speakers C and D are added only if the config sets them.
    speaker_devices = {"a": speakers["speaker_a_device"], "b": speakers["speaker_b_device"]}

    for name in ("c", "d"):
        if f"speaker_{name}_device" in speakers:
            speaker_devices[name] = speakers[f"speaker_{name}_device"]

    latency_s = _non_negative(speakers["latency_s"], "hardware.speakers.latency_s")
    if latency_s >= MAX_PLAYBACK_LATENCY_S:
        raise PipelineError(f"hardware.speakers.latency_s must be below "
                            f"{MAX_PLAYBACK_LATENCY_S} s; got {latency_s}")

    volume = None
    if "volume" in speakers:
        volume = _number(speakers["volume"], "hardware.speakers.volume")
        if not 0 < volume <= 1:
            raise PipelineError(f"hardware.speakers.volume must be in (0, 1]; got {volume}")

    if speakers["speaker_a_device"] == speakers["speaker_b_device"]:
        raise PipelineError("hardware.speakers: speaker_a_device and speaker_b_device are "
                            "the same device")

    return Config(
        gsc_test_dir=_path(datasets["gsc_test_dir"], "datasets.gsc_test_dir", base_dir),
        dcase_test_dir=_path(datasets["dcase_test_dir"], "datasets.dcase_test_dir", base_dir),

        sample_rate_hz=sample_rate_hz,
        duration_s=_positive(recording["duration_s"], "recording.duration_s"),

        plan_id=_text(experiment["plan_id"], "experiment.plan_id"),
        rooms=experiment_list("rooms", _text),
        microphone_heights_m=experiment_list("microphone_heights_m", _non_negative),
        speaker_distances_m=experiment_list("speaker_distances_m", _positive),
        speaker_heights_m=experiment_list("speaker_heights_m", _non_negative),
        target_angles_deg=target_angles_deg,
        keyword_classes=keyword_classes,
        interference_conditions=interference_conditions,

        start_margin_s=_non_negative(timing["start_margin_s"], "timing.start_margin_s"),
        end_margin_s=_non_negative(timing["end_margin_s"], "timing.end_margin_s"),

        random_seed=random_seed,

        serial_port=_text(rotation["serial_port"], "hardware.rotation.serial_port"),
        recorder_host=_text(recorder["host"], "hardware.recorder.host"),
        playback_latency_s=latency_s,

        # Checked by pyserial, the socket and sounddevice when record connects.
        recorder_port=recorder["port"],
        speaker_devices=speaker_devices,
        speaker_device_name=(_text(speakers["device_name"], "hardware.speakers.device_name")
                             if "device_name" in speakers else None),
        playback_rate_hz=speakers["playback_rate_hz"],
        speaker_volume=volume,
    )


def _check_keys(data: Any, name: str, keys: set[str]) -> None:
    if not isinstance(data, dict):
        raise PipelineError(f"{name} must be a JSON object")

    missing = sorted(keys - OPTIONAL_KEYS - data.keys())
    if missing:
        raise PipelineError(f"{name} is missing the keys {missing}")

    unknown = sorted(data.keys() - keys)
    if unknown:
        raise PipelineError(f"{name} has unknown keys {unknown}")


# -- checks shared by several values -----------------------------------------
# Each returns the value or raises PipelineError. bool is rejected explicitly,
# because Python treats True and False as integers.

def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PipelineError(f"{name} must be a finite number; got {value!r}")
    return float(value)


def _integer(value: Any, name: str) -> int:
    if type(value) is not int:
        raise PipelineError(f"{name} must be an integer; got {value!r}")
    return value


def _non_negative(value: Any, name: str) -> float:
    number = _number(value, name)
    if number < 0:
        raise PipelineError(f"{name} must be >= 0; got {number}")
    return number


def _positive(value: Any, name: str) -> float:
    number = _number(value, name)
    if number <= 0:
        raise PipelineError(f"{name} must be > 0; got {number}")
    return number


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise PipelineError(f"{name} must be a non-empty string")
    return value


def _path(value: Any, name: str, base_dir: Path) -> Path:
    # Joining an absolute path onto base_dir leaves it unchanged.
    return (base_dir / Path(_text(value, name)).expanduser()).resolve()


def _list(value: Any, name: str, check_item) -> tuple:
    """Check each item of a non-empty list without duplicates; return it as a tuple."""
    if not isinstance(value, list) or not value:
        raise PipelineError(f"{name} must be a non-empty list")

    items = tuple(check_item(item, f"{name}[]") for item in value)

    if len(set(items)) != len(items):
        raise PipelineError(f"{name} contains duplicate values")

    return items

