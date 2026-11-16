"""Find the test clips of GSC (keywords) and DCASE 2016 (sound events).

Both test splits are laid out as <test_dir>/<label>/<clip>.wav.
Each clip is a dict with dataset, file, label and duration_s.
"""

from pathlib import Path

import soundfile as sf

from .config import UNKNOWN
from .errors import PipelineError


def find_dcase_clips(test_dir: Path) -> list[dict]:
    """Return every DCASE test clip, sorted by path."""
    clips = []

    for label in _label_folders(test_dir):
        clips += _scan_folder("dcase", test_dir, label)

    return clips


def find_gsc_clips(test_dir: Path, target_words: tuple[str, ...],
                   include_unknown: bool) -> dict[str, list[dict]]:
    """Return the clips of each target word.

    With include_unknown, also return an unknown pool with all other words.
    """
    pools = {word: _scan_folder("gsc", test_dir, word) for word in target_words}

    if include_unknown:
        pools[UNKNOWN] = []

        for word in _label_folders(test_dir):
            if word not in target_words:
                pools[UNKNOWN] += _scan_folder("gsc", test_dir, word)

    return pools


def _label_folders(test_dir: Path) -> list[str]:
    """Return the sorted label folders."""
    if not test_dir.is_dir():
        raise PipelineError(f"test directory not found: {test_dir}")

    labels = []

    for folder in test_dir.iterdir():
        skipped = folder.name.startswith(("_", ".")) or folder.name == "silence"

        if folder.is_dir() and not skipped:
            labels.append(folder.name)

    return sorted(labels)


def _scan_folder(dataset: str, test_dir: Path, label: str) -> list[dict]:
    """Return one clip per WAV file of test_dir/label, sorted by name."""
    folder = test_dir / label

    if not folder.is_dir():
        raise PipelineError(f"label folder not found: {folder}")

    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".wav" and p.is_file())

    if not paths:
        raise PipelineError(f"{folder} contains no WAV files")

    clips = []

    for path in paths:
        try:
            info = sf.info(str(path))
        except RuntimeError as exc:   # soundfile's error for unreadable files
            raise PipelineError(f"cannot read audio header of {path}: {exc}") from None

        clips.append({
            "dataset": dataset,
            "file": f"{label}/{path.name}",
            "label": label,
            "duration_s": info.frames / info.samplerate,
        })

    return clips

