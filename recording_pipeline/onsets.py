"""Check that every recorded event starts where its label says.

Labels are not corrected.

To find sources we use cross-correlation between the original audio sample
and the recorded sample. The search is done in the window around the
onset values written in the recording metadata.
"""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

SEARCH_WINDOW_S = 0.5     # how far from its label a source is searched for
TOLERANCE_S = 0.040       # largest accepted |measured - planned| onset
MIN_CORRELATION = 0.3     # below this, the source counts as not found


def find_onset(audio: np.ndarray, rate: int, source: np.ndarray, planned_onset_s: float,
               search_window_s: float = SEARCH_WINDOW_S) -> tuple[float, float]:
    """Return (onset_s, correlation) of source in audio (frames x channels).

    Only lags near the planned onset are searched. Each channel is searched
    separately, and the medians are returned.
    """
    # The lags (start samples) searched: near the planned onset, with the whole source in the file.
    planned = round(planned_onset_s * rate)
    window = round(search_window_s * rate)

    first_lag = max(0, planned - window)
    last_lag = min(len(audio) - len(source), planned + window)

    if last_lag < first_lag:
        raise ValueError(f"the source does not fit in the file around {planned_onset_s} s")

    lags = []
    correlations = []
    for channel in audio.T:
        # matched[k] is the correlation with the source starting at first_lag + k.
        segment = channel[first_lag:last_lag + len(source)]
        matched = np.abs(correlate(segment, source, mode="valid", method="fft"))
        best = int(np.argmax(matched))
        lags.append(first_lag + best)

        # Normalized correlation at that lag is used as a confidence metric.
        aligned = segment[best:best + len(source)]
        norm = np.linalg.norm(aligned) * np.linalg.norm(source)
        correlations.append(matched[best] / norm if norm > 1e-12 else 0.0)

    return float(np.median(lags)) / rate, float(np.median(correlations))


def load_source(path: Path, rate: int) -> np.ndarray:
    """Load a source clip as mono, at the recording's sample rate."""
    source, source_rate = sf.read(str(path), dtype="float64", always_2d=True)
    source = source.mean(axis=1)

    if source_rate != rate:
        ratio = Fraction(rate, source_rate)
        source = resample_poly(source, ratio.numerator, ratio.denominator)

    return source


def check_recording(metadata: dict, audio: np.ndarray, rate: int,
                    tolerance_s: float = TOLERANCE_S) -> tuple[list[str], list[str]]:
    """Measure the events of one recording. Return (report lines, failures)."""
    report = []
    failures = []

    for event in metadata["events"]:
        source = load_source(Path(metadata["source_roots"][event["dataset"]]) / event["file"], rate)
        onset, correlation = find_onset(audio, rate, source, event["onset_s"])
        error_s = onset - event["onset_s"]   # positive: the sound came late

        name = f"{metadata['recording_id']} {event['role']} {event['class']}"
        report.append(f"{name}: {error_s * 1e3:+.1f} ms, correlation {correlation:.2f}")

        if correlation < MIN_CORRELATION:
            failures.append(f"{name}: not found (correlation {correlation:.2f})")
        elif abs(error_s) > tolerance_s:
            failures.append(f"{name}: {error_s * 1e3:+.1f} ms from its label "
                            f"(tolerance {tolerance_s * 1e3:.1f} ms)")

    return report, failures


def check_dataset(dataset_dir: Path, tolerance_s: float = TOLERANCE_S,
                  verbose: bool = False) -> bool:
    """Check every finished recording. Print failures; return True if there are none."""
    dataset_dir = Path(dataset_dir)
    paths = sorted((dataset_dir / "metadata").glob("*.json"))

    if not paths:
        print(f"no metadata in {dataset_dir}")
        return False

    failed = 0
    for path in paths:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        wav = dataset_dir / "recordings" / metadata["filename"]
        audio, rate = sf.read(str(wav), dtype="float64", always_2d=True)

        report, failures = check_recording(metadata, audio, rate, tolerance_s)

        if verbose:
            print("\n".join(report))
        if failures:
            failed += 1
            print("FAIL " + "\n     ".join(failures))

    print(f"{len(paths) - failed}/{len(paths)} recordings passed")

    return failed == 0

