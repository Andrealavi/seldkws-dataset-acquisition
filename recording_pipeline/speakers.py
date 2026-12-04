"""Play clips on the speakers through sounddevice.

Each speaker keeps one stream open for the whole session and plays silence
between clips, so Bluetooth speakers never go to sleep. Clips are resampled
to the stream's rate in prepare, so play can start them at once.

If a volume is given, connect sets the device's macOS volume to it, and
prepare sets it again if it has changed since (a volume key, a reconnection).
"""

import logging
import threading
from fractions import Fraction
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

from .errors import PipelineError
from .volume import VOLUME_TOLERANCE, DeviceVolume

log = logging.getLogger(__name__)


def load_resampled(path: Path, rate_hz: int) -> np.ndarray:
    """Load a mono audio file as float32 samples at rate_hz."""
    try:
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    except RuntimeError as exc:
        raise PipelineError(f"cannot load {path}: {exc}") from None

    if data.shape[1] != 1:
        raise PipelineError(f"{path} has {data.shape[1]} channels; sources must be mono")

    data = data[:, 0]

    if rate != rate_hz:
        # resample_poly needs the exact ratio.
        ratio = Fraction(rate_hz, rate)
        data = resample_poly(data, ratio.numerator, ratio.denominator).astype(np.float32)

    return data


def build_speakers(config, four_speakers: bool) -> dict:
    """Return speakers A and B, plus C and D with four_speakers."""
    # C and D are optional in the configuration; A and B are always there.
    if four_speakers and not {"c", "d"} <= config.speaker_devices.keys():
        raise PipelineError("--four-speakers needs hardware.speakers.speaker_c_device "
                            "and speaker_d_device in the configuration")

    names = ("a", "b", "c", "d") if four_speakers else ("a", "b")

    return {name: Speaker(config.speaker_devices[name], name, config.playback_rate_hz,
                          config.speaker_device_name,
                          config.speaker_volume)
            for name in names}


class Speaker:
    """One output device.
    Thread locks are used in prepare, play and stop so that these operations
    finish completely and there is no interference in the thread created by
    sounddevice.
    """

    def __init__(self, device: int | str, name: str, rate_hz: int,
                 expected_name: str | None = None, volume: float | None = None) -> None:
        self.device = device
        self.name = name
        self.rate_hz = rate_hz
        self.expected_name = expected_name   # checked in connect, if given
        self.volume = volume                 # set in connect, if given
        self._stream = None
        self._volume_control = None

        # Shared with the callback thread.
        self._lock = threading.Lock()
        self._clip = None       # samples of the prepared clip, or None
        self._position = 0      # index of the next sample to play
        self._playing = False
        self._underflows = 0    # times the device ran out of samples while playing

    def connect(self) -> None:
        # Device numbers change when a Bluetooth speaker disconnects or
        # reconnects, so check what the number points to before playing on it.
        try:
            info = sd.query_devices(self.device, "output")
        except (ValueError, sd.PortAudioError) as exc:
            raise PipelineError(f"speaker {self.name}: no output device {self.device!r} "
                                f"({exc}); is the speaker connected? List the devices with "
                                "'python -m sounddevice'") from None

        if self.expected_name is not None and info["name"] != self.expected_name:
            raise PipelineError(f"speaker {self.name}: device {self.device!r} is "
                                f"{info['name']!r}, not {self.expected_name!r}. Device numbers "
                                "change when a Bluetooth speaker reconnects: list them with "
                                "'python -m sounddevice' and update the config")

        log.info("opening speaker %s: device %r (%s)", self.name, self.device, info["name"])

        try:
            stream = sd.OutputStream(device=self.device, channels=1, dtype="float32",
                                     samplerate=self.rate_hz, latency="low",
                                     callback=self._callback)
            stream.start()
        except (ValueError, sd.PortAudioError) as exc:
            raise PipelineError(f"speaker {self.name}: cannot open {self.device!r} "
                                f"at {self.rate_hz} Hz: {exc}") from None

        self._stream = stream

        # Set after opening the stream: macOS may restore a Bluetooth speaker's
        # last volume when it starts playing.
        if self.volume is None:
            log.warning("speaker %s: no volume configured; playing at the current system "
                        "volume", self.name)
        else:
            self._volume_control = DeviceVolume(self.device)
            previous = self._volume_control.get()
            self._volume_control.set(self.volume)
            log.info("speaker %s: volume set to %.0f%% (was %.0f%%)", self.name,
                     self.volume * 100, previous * 100)

    def check_volume(self) -> None:
        """Set the volume again if it has changed since connect."""
        if self._volume_control is None:
            return

        current = self._volume_control.get()
        if abs(current - self.volume) > VOLUME_TOLERANCE:
            log.warning("speaker %s: volume changed to %.0f%%; setting it back to %.0f%%",
                        self.name, current * 100, self.volume * 100)
            self._volume_control.set(self.volume)

    def prepare(self, path: Path) -> None:
        """Load the clip that the next play() will start."""
        self.check_volume()
        clip = load_resampled(path, self.rate_hz)

        with self._lock:
            self._clip = clip
            self._position = 0
            self._playing = False

    def play(self) -> None:
        """Start the clip."""
        with self._lock:
            if self._clip is None or self._playing:
                raise PipelineError(f"speaker {self.name}: play() without a prepared clip")

            self._playing = True

    def stop(self) -> None:
        with self._lock:
            self._clip = None
            self._playing = False
            underflows = self._underflows
            self._underflows = 0

        # An underflow is a gap in the audio. The onset check will catch it.
        if underflows:
            log.warning("speaker %s underflowed %d time(s) during playback", self.name, underflows)

    def close(self) -> None:
        self.stop()

        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _callback(self, outdata: np.ndarray, frames: int, time, status) -> None:
        """Fill outdata with the next samples of the clip, or with silence."""
        out = outdata[:, 0]

        with self._lock:
            if not self._playing:
                out[:] = 0
                return

            if status.output_underflow:
                self._underflows += 1

            # The last chunk of a clip is shorter than the buffer: pad it with silence.
            chunk = self._clip[self._position:self._position + len(out)]
            out[:len(chunk)] = chunk
            out[len(chunk):] = 0
            self._position += len(chunk)

            if self._position >= len(self._clip):   # the clip has ended
                self._clip = None
                self._playing = False

