"""Generate the recording plan.

The plan is just a JSON file that fixes the recordings beforehand.

The generated JSON file is created using with the following structure:

    blocks          one per physical setup (room, heights, distance)
    angles          one per keyword direction; the array rotates once per angle
    recordings      one per keyword class, with and without interference
    events          the clips played, with their labels and speaker

DOAs are in degrees, counterclockwise.

The two speakers stand opposite each other.
The servo turns only 180 deg, so speaker A covers DOAs 0-180 and speaker B is opposite.

Keyword clips are never reused. Interference clips are unique within a block
and reused evenly across blocks. Both clips of a recording start together.
"""

import itertools
import json
import random
from pathlib import Path

from .config import SILENCE, TARGET_KEYWORDS, UNKNOWN, Config
from .datasets import find_dcase_clips, find_gsc_clips
from .errors import PipelineError

PLAN_VERSION = 3

# Times are rounded to the microsecond: far below one sample at 32 kHz.
TIME_DECIMALS = 6


def speaker_a_position(target_doa_deg: float) -> tuple[float, str]:
    """Return (speaker A's DOA, speaker playing the keyword) for a keyword DOA."""
    if target_doa_deg <= 180:
        return target_doa_deg, "a"

    return target_doa_deg - 180, "b"


def build_plan(config: Config) -> dict:
    """Scan the datasets and return the complete plan."""
    rng = random.Random(config.random_seed)

    setups = list(itertools.product(config.rooms, config.microphone_heights_m,
                                    config.speaker_distances_m, config.speaker_heights_m))

    keyword_clips = _draw_keyword_clips(config, len(setups), rng)

    dcase_clips = find_dcase_clips(config.dcase_test_dir)
    interference_count = (len(config.target_angles_deg) * len(config.keyword_classes)
                          * config.interference_conditions.count(True))
    if len(dcase_clips) < interference_count:
        raise PipelineError(f"each block has {interference_count} interference recordings "
                            f"but only {len(dcase_clips)} DCASE test clips exist")

    # Deal the clips like a shuffled deck, starting over when it runs out.
    dcase_deck = itertools.cycle(rng.sample(dcase_clips, len(dcase_clips)))

    # Recording IDs run through the whole plan: R00001, R00002, etc.
    recording_ids = (f"R{number:05d}" for number in itertools.count(1))

    blocks = []
    for block_number, (room, mic_height, distance, height) in enumerate(setups, start=1):
        block_id = f"block_{block_number:03d}"
        setup = {
            "room": room,
            "microphone_height_m": mic_height,
            "speaker_distance_m": distance,
            "speaker_height_m": height,
        }

        interference_clips = [next(dcase_deck) for _ in range(interference_count)]
        rng.shuffle(interference_clips)   # decouple deck order from angle/keyword order

        angles = _block_angles(config, setup, recording_ids, keyword_clips,
                               iter(interference_clips), rng)
        blocks.append({"block_id": block_id, "setup": setup, "angles": angles})

    return {
        "plan_id": config.plan_id,
        "plan_version": PLAN_VERSION,
        "random_seed": config.random_seed,
        "sample_rate_hz": config.sample_rate_hz,
        "recording_duration_s": config.duration_s,
        "timing": {"start_margin_s": config.start_margin_s, "end_margin_s": config.end_margin_s},
        "source_roots": {"gsc": str(config.gsc_test_dir), "dcase": str(config.dcase_test_dir)},
        "blocks": blocks,
    }


def _draw_keyword_clips(config: Config, block_count: int, rng: random.Random) -> dict:
    """Draw all keyword clips of the plan, so that none repeats.

    Return one iterator of clips per keyword class.
    """
    targets = tuple(k for k in config.keyword_classes if k in TARGET_KEYWORDS)

    gsc = find_gsc_clips(config.gsc_test_dir, targets,
                         include_unknown=UNKNOWN in config.keyword_classes)

    # Each keyword class is recorded once per block, angle and interference condition.
    needed = block_count * len(config.target_angles_deg) * len(config.interference_conditions)

    clips = {}
    for keyword in config.keyword_classes:
        if keyword == SILENCE:
            continue

        pool = gsc[keyword]

        if len(pool) < needed:
            raise PipelineError(f"GSC class {keyword!r} has {len(pool)} test clips "
                                f"but the plan needs {needed} distinct ones")

        clips[keyword] = iter(rng.sample(pool, needed))

    return clips


def _block_angles(config: Config, setup: dict, recording_ids, keyword_clips: dict,
                  interference_clips, rng: random.Random) -> list[dict]:
    """Return the angles of one block, each with its recordings."""
    angles = []
    for doa in config.target_angles_deg:
        speaker_a_doa, keyword_speaker = speaker_a_position(doa)

        recordings = []
        for keyword, with_interference in itertools.product(config.keyword_classes,
                                                            config.interference_conditions):
            recording_id = next(recording_ids)
            target = None if keyword == SILENCE else next(keyword_clips[keyword])
            interference = next(interference_clips) if with_interference else None

            recordings.append({
                "id": recording_id,
                "filename": f"{recording_id}.WAV",
                "keyword_class": keyword,
                "interference_enabled": with_interference,
                "events": _events(recording_id, keyword, target, interference,
                                  doa, keyword_speaker, setup, config, rng),
            })

        angles.append({
            "target_doa_deg": doa,
            "speaker_a_doa_deg": speaker_a_doa,
            "recordings": recordings,
        })

    return angles


def _events(recording_id: str, keyword: str, target: dict | None, interference: dict | None,
            doa: float, keyword_speaker: str, setup: dict, config: Config,
            rng: random.Random) -> list[dict]:
    """Return the events of one recording. All clips start at the same random onset."""
    clips = [clip for clip in (target, interference) if clip is not None]

    if not clips:
        return []   # silence without interference: nothing is played

    # The longest clip must end before the end margin.
    latest_onset = config.duration_s - config.end_margin_s - max(c["duration_s"] for c in clips)

    if latest_onset < config.start_margin_s:
        raise PipelineError(f"{recording_id}: its clips do not fit between the timing margins")

    onset = round(rng.uniform(config.start_margin_s, latest_onset), TIME_DECIMALS)

    events = []
    if target is not None:
        event = _event("target", keyword, target, onset, doa, keyword_speaker, setup)

        if keyword == UNKNOWN:
            event["source_class"] = target["label"]   # the word actually spoken

        events.append(event)

    if interference is not None:
        other_speaker = "b" if keyword_speaker == "a" else "a"
        opposite_doa = (doa + 180) % 360
        events.append(_event("interference", interference["label"], interference, onset,
                             opposite_doa, other_speaker, setup))

    return events


def _event(role: str, label: str, clip: dict, onset: float, doa: float, speaker: str,
           setup: dict) -> dict:
    return {
        "role": role,
        "class": label,
        "speaker": speaker,
        "dataset": clip["dataset"],
        "file": clip["file"],
        "onset_s": onset,
        "offset_s": round(onset + clip["duration_s"], TIME_DECIMALS),
        "source_duration_s": clip["duration_s"],
        "doa_deg": doa,
        "distance_m": setup["speaker_distance_m"],
        "height_m": setup["speaker_height_m"],
    }


def iter_recordings(plan: dict):
    """Yield (block, angle, recording) in execution order."""
    for block in plan["blocks"]:
        for angle in block["angles"]:
            for recording in angle["recordings"]:
                yield block, angle, recording


def save_plan(plan: dict, path: Path) -> None:
    """Write plan to path; an existing plan is never overwritten."""
    path = Path(path)
    if path.exists():
        raise PipelineError(f"{path} already exists; recording plans are never overwritten")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

