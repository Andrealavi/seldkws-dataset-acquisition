"""Check recorded clips against their labelled start times."""

import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import resample_poly

SEARCH_WINDOW_S = 1.0
TOLERANCE_S = 0.040
ANALYSIS_RATE = 64_000  # 62.5 microseconds per sample is enough for the timing check.
BETA = 0.75
PEAK_RADIUS_S = 0.003  # Ignore the peak's immediate neighbours when measuring noise.
MIC_TOLERANCE_S = 0.003  # Allow small arrival-time differences across the array.

# There are two checks: strong and weak. This distinction has been introduced
# to reduce human intervention on undetected events.
# It might happen that the algorithm does not detect a sound, even though it is
# present in the sample. Therefore, a second, weaker, check is applied.
# A human evaluator will check in detail only samples that fail both checks.
STRONG_PSR = 9.0
WEAK_PSR = 7.0


def gcc_phat(
	channel: np.ndarray,
	reference_conjugate: np.ndarray,
	fft_size: int,
	valid_starts: int,
) -> np.ndarray:
	"""Return one absolute GCC-PHAT-beta score per possible start of the full clip."""
	# Remove the channel's DC offset before computing the cross-power spectrum.
	recorded = rfft(channel - channel.mean(), fft_size)

	# Reference FFT is given to avoid redundant computations.
	cross = recorded * reference_conjugate

	# Extract magnitude from spectrum.
	# It gives information about frequencies that are shared.
	magnitude = np.abs(cross)

	# Apply magnitude normalization (whitening) using the special beta
	# parameter to tune it.
	# Clamp weights to increase number stability.
	weights = np.maximum(magnitude, 1e-12) ** BETA
	cross /= weights

	# Keep only starts where the full clip fits in the segment.
	scores = irfft(cross, fft_size)

	return np.abs(scores[:valid_starts])


def peak_to_sidelobe_ratio(scores: np.ndarray, peak: int, rate: int) -> float:
	"""Measure how far the peak stands above nearby scores within 100 ms.
	PSR is used as a confidence metric for our estimation.
	"""
	# Peak and its neighborhood are excluded from the computation.
	peak_radius = round(PEAK_RADIUS_S * rate)
	search_radius = round(0.1 * rate)

	# Take the samples on either side of the peak, excluding its nearest
	# neighbors.
	left_start = max(0, peak - search_radius)
	left_stop = max(0, peak - peak_radius)

	left = scores[left_start:left_stop]
	right = scores[peak + peak_radius + 1 : peak + search_radius + 1]

	sidelobes = np.concatenate((left, right))

	if sidelobes.size == 0:
		return 0.0

	spread = sidelobes.std()
	if spread == 0:
		return 0.0

	# Standardize peak height.
	peak_height = scores[peak] - sidelobes.mean()

	return float(peak_height / spread)


def consensus_onset(
	peaks: list[int], ratios: list[float], rate: int
) -> tuple[float | None, str]:
	"""Return the onset in seconds and detection strength from per-microphone peaks."""
	# There is one peak per mic.
	majority = len(peaks) // 2 + 1
	tolerance = round(MIC_TOLERANCE_S * rate)

	# Relax only the PSR cutoff. Both attempts require a majority of all microphones.
	for strength, cutoff in (("strong", STRONG_PSR), ("weak", WEAK_PSR)):
		candidates = []
		for peak, ratio in zip(peaks, ratios):
			# Check if the peak has a good enough PSR value.
			if ratio >= cutoff:
				candidates.append(peak)

		if len(candidates) < majority:
			continue

		# Take the middle value among the peaks. Use the median to avoid
		# influence from mic outliers.
		centre = np.median(candidates)
		agreeing = [peak for peak in candidates if abs(peak - centre) <= tolerance]

		if len(agreeing) >= majority:
			onset_s = float(np.median(agreeing)) / rate
			return onset_s, strength

	return None, "not found"


def find_onset(
	audio: np.ndarray,
	rate: int,
	source: np.ndarray,
	planned_onset_s: float,
	search_window_s: float = SEARCH_WINDOW_S,
	*,
	retry_full_recording: bool = True,
) -> tuple[float | None, str]:
	"""Search near the label first, then across the recording if no match was found."""
	last_start = len(audio) - len(source)
	if len(source) == 0 or last_start < 0:
		return None, "not found"

	planned = round(planned_onset_s * rate)
	window = round(search_window_s * rate)
	first = max(0, planned - window)
	last = min(last_start, planned + window)

	if first <= last:
		onset, strength = search_onset(audio, rate, source, first, last)
		if onset is not None:
			return onset, strength

	already_searched_all = first == 0 and last == last_start
	if not retry_full_recording or already_searched_all:
		return None, "not found"

	return search_onset(audio, rate, source, 0, last_start)


def search_onset(
	audio: np.ndarray, rate: int, source: np.ndarray, first: int, last: int
) -> tuple[float | None, str]:
	"""Try strong and weak detection for clip starts from first through last."""
	segment = audio[first : last + len(source)]
	valid_starts = last - first + 1

	# Pad for linear correlation so the segment's end cannot wrap to its start.
	correlation_length = len(segment) + len(source) - 1
	fft_size = next_fast_len(correlation_length, real=True)

	# All microphones share the same reference spectrum.
	centered_source = source - source.mean()
	reference_conjugate = rfft(centered_source, fft_size).conj()

	peaks = []
	ratios = []

	for channel in segment.T:
		scores = gcc_phat(channel, reference_conjugate, fft_size, valid_starts)
		peak = int(np.argmax(scores))
		ratio = peak_to_sidelobe_ratio(scores, peak, rate)

		# Convert the peak from a offset to a recording sample.
		peaks.append(first + peak)
		ratios.append(ratio)

	return consensus_onset(peaks, ratios, rate)


def load_source(path: Path, rate: int) -> np.ndarray:
	"""Load a source clip as mono at the analysis rate."""
	source, source_rate = sf.read(str(path), dtype="float32", always_2d=True)
	source = source.mean(axis=1)

	if source_rate != rate:
		ratio = Fraction(rate, source_rate)
		source = resample_poly(source, ratio.numerator, ratio.denominator)

	return source


def check_recording(
	metadata: dict[str, Any],
	audio: np.ndarray,
	rate: int,
	tolerance_s: float = TOLERANCE_S,
	verbose: bool = False,
) -> bool:
	"""Report event results and return True if every event passes."""
	passed = True

	# Check can be done at a different sampling rates to reduce the amount of
	# computations.
	# The default value is 64 kHz. Reduce it if you want a faster check.
	# Increasing the value gives more accurate results, even though there are
	# diminishing returns and incresing number of computations.
	# The ideal value of ANALYSIS_RATE should be equal or higher than the
	# sampling rate of the sources that have to be checked (GSC and DCASE2016
	# Task 2 in our case).
	if rate > ANALYSIS_RATE:
		audio = resample_poly(audio, ANALYSIS_RATE, rate, axis=0)
		rate = ANALYSIS_RATE

	for event in metadata["events"]:
		source_root = Path(metadata["source_roots"][event["dataset"]])
		source = load_source(source_root / event["file"], rate)

		planned = event["onset_s"]
		onset, strength = find_onset(audio, rate, source, planned)

		name = f"{metadata['recording_id']} {event['role']} {event['class']}"
		label = f"labelled {planned:.3f} s"

		if onset is None:
			passed = False
			print(f"FAIL [UNDETECTED] {name}: {label}")

			continue

		error = onset - planned
		error_ms = round(error * 1000)
		estimate = f"estimated {onset:.3f} s ({error_ms:+d} ms)"
		details = f"{name}: {label}, {estimate}"

		if abs(error) > tolerance_s:
			reason = (
				"TIMING ERROR" if strength == "strong" else "UNCERTAIN TIMING ERROR"
			)
			passed = False

			print(f"FAIL [{reason}] {details}")
		elif verbose:
			print(f"PASS [{strength.upper()} MATCH] {details}")

	return passed


def check_dataset(
	dataset_dir: Path, tolerance_s: float = TOLERANCE_S, verbose: bool = False
) -> bool:
	"""Check recordings with labelled events."""
	dataset_dir = Path(dataset_dir)
	paths = sorted((dataset_dir / "metadata").glob("*.json"))

	if not paths:
		print(f"no metadata in {dataset_dir}")
		return False

	failed = 0
	skipped = 0

	for path in paths:
		metadata = json.loads(path.read_text(encoding="utf-8"))
		if not metadata["events"]:
			skipped += 1
			continue

		wav = dataset_dir / "recordings" / metadata["filename"]
		audio, rate = sf.read(str(wav), dtype="float32", always_2d=True)

		if not check_recording(metadata, audio, rate, tolerance_s, verbose):
			failed += 1

	if skipped:
		print(f"Recordings skipped (no labelled events): {skipped}")

	checked = len(paths) - skipped
	if checked:
		print(f"{checked - failed}/{checked} recordings passed")

	return failed == 0
