"""Read and set the output volume of a sounddevice device through macOS Core Audio.

sounddevice (PortAudio) cannot change a device's volume, so this module calls
Core Audio directly through ctypes. The volume is the 0-1 value of the macOS
volume slider (0.5 is 50% in the menu bar). For a Bluetooth speaker with
absolute volume, macOS sends it to the speaker.

PortAudio numbers the Core Audio devices in the order Core Audio lists them,
so a device is found by its position. The names are compared too, to catch an
order that differs.
"""

import ctypes
import ctypes.util
import sys

import sounddevice as sd

from .errors import PipelineError

# Two volumes closer than this are the same (Core Audio rounds the value it stores).
VOLUME_TOLERANCE = 0.01


def _fourcc(code: str) -> int:
    return int.from_bytes(code.encode("ascii"), "big")


SYSTEM_OBJECT = 1
ELEMENT_MAIN = 0
SCOPE_GLOBAL = _fourcc("glob")
SCOPE_OUTPUT = _fourcc("outp")
PROPERTY_DEVICES = _fourcc("dev#")
PROPERTY_NAME = _fourcc("lnam")
PROPERTY_VIRTUAL_MAIN_VOLUME = _fourcc("vmvc")   # the macOS volume slider
PROPERTY_VOLUME = _fourcc("volm")
PROPERTY_MUTE = _fourcc("mute")
CF_STRING_ENCODING_UTF8 = 0x08000100


class _Address(ctypes.Structure):
    _fields_ = [("selector", ctypes.c_uint32),
                ("scope", ctypes.c_uint32),
                ("element", ctypes.c_uint32)]


_libraries = None


def _load():
    """Return (CoreAudio, AudioToolbox, CoreFoundation), loaded once."""
    global _libraries

    if _libraries is None:
        if sys.platform != "darwin":
            raise PipelineError("hardware.speakers.volume can only be set on macOS; "
                                "leave it out and set the volume by hand")

        core_audio = ctypes.CDLL(ctypes.util.find_library("CoreAudio"))
        toolbox = ctypes.CDLL(ctypes.util.find_library("AudioToolbox"))
        foundation = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))

        address = ctypes.POINTER(_Address)
        size = ctypes.POINTER(ctypes.c_uint32)

        # The AudioObject and AudioHardwareService functions share their signatures.
        for library, prefix in ((core_audio, "AudioObject"), (toolbox, "AudioHardwareService")):
            getattr(library, f"{prefix}HasProperty").restype = ctypes.c_ubyte
            getattr(library, f"{prefix}HasProperty").argtypes = [ctypes.c_uint32, address]
            getattr(library, f"{prefix}IsPropertySettable").restype = ctypes.c_int32
            getattr(library, f"{prefix}IsPropertySettable").argtypes = [
                ctypes.c_uint32, address, ctypes.POINTER(ctypes.c_ubyte)]
            getattr(library, f"{prefix}GetPropertyData").restype = ctypes.c_int32
            getattr(library, f"{prefix}GetPropertyData").argtypes = [
                ctypes.c_uint32, address, ctypes.c_uint32, ctypes.c_void_p, size, ctypes.c_void_p]
            getattr(library, f"{prefix}SetPropertyData").restype = ctypes.c_int32
            getattr(library, f"{prefix}SetPropertyData").argtypes = [
                ctypes.c_uint32, address, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
                ctypes.c_void_p]

        core_audio.AudioObjectGetPropertyDataSize.restype = ctypes.c_int32
        core_audio.AudioObjectGetPropertyDataSize.argtypes = [
            ctypes.c_uint32, address, ctypes.c_uint32, ctypes.c_void_p, size]

        foundation.CFStringGetCString.restype = ctypes.c_ubyte
        foundation.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                                  ctypes.c_long, ctypes.c_uint32]
        foundation.CFRelease.argtypes = [ctypes.c_void_p]

        _libraries = core_audio, toolbox, foundation

    return _libraries


# -- Core Audio properties ---------------------------------------------------

class _Property:
    """One property of a Core Audio object, read and written as a C value."""

    def __init__(self, object_id: int, selector: int, scope: int, element: int,
                 ctype, service: bool = False) -> None:
        core_audio, toolbox, _ = _load()
        self.object_id = object_id
        self.address = _Address(selector, scope, element)
        self.ctype = ctype
        self.prefix = "AudioHardwareService" if service else "AudioObject"
        self.library = toolbox if service else core_audio

    def _call(self, name, *args):
        return getattr(self.library, f"{self.prefix}{name}")(self.object_id,
                                                             ctypes.byref(self.address), *args)

    def settable(self) -> bool:
        if not self._call("HasProperty"):
            return False
        flag = ctypes.c_ubyte(0)
        return self._call("IsPropertySettable", ctypes.byref(flag)) == 0 and bool(flag.value)

    def get(self):
        value = self.ctype()
        size = ctypes.c_uint32(ctypes.sizeof(value))
        status = self._call("GetPropertyData", 0, None, ctypes.byref(size), ctypes.byref(value))
        if status != 0:
            raise OSError(f"Core Audio error {status}")
        return value.value

    def set(self, value) -> None:
        data = self.ctype(value)
        status = self._call("SetPropertyData", 0, None, ctypes.sizeof(data), ctypes.byref(data))
        if status != 0:
            raise OSError(f"Core Audio error {status}")


def _core_audio_devices() -> list[tuple[int, str]]:
    """Return (device ID, name) of every Core Audio device, in Core Audio's order."""
    core_audio, _, foundation = _load()
    address = _Address(PROPERTY_DEVICES, SCOPE_GLOBAL, ELEMENT_MAIN)
    size = ctypes.c_uint32(0)

    if core_audio.AudioObjectGetPropertyDataSize(SYSTEM_OBJECT, ctypes.byref(address), 0, None,
                                                 ctypes.byref(size)) != 0:
        raise PipelineError("cannot list the Core Audio devices")

    ids = (ctypes.c_uint32 * (size.value // 4))()
    if core_audio.AudioObjectGetPropertyData(SYSTEM_OBJECT, ctypes.byref(address), 0, None,
                                             ctypes.byref(size), ids) != 0:
        raise PipelineError("cannot list the Core Audio devices")

    devices = []
    for device_id in ids:
        name = _Property(device_id, PROPERTY_NAME, SCOPE_GLOBAL, ELEMENT_MAIN, ctypes.c_void_p)
        try:
            string = name.get()
        except OSError:
            devices.append((device_id, ""))
            continue

        buffer = ctypes.create_string_buffer(1024)
        foundation.CFStringGetCString(string, buffer, len(buffer), CF_STRING_ENCODING_UTF8)
        foundation.CFRelease(string)
        devices.append((device_id, buffer.value.decode("utf-8")))

    return devices


def _core_audio_id(device: int | str) -> int:
    """Return the Core Audio ID of a sounddevice output device."""
    info = sd.query_devices(device, "output")
    hostapi = sd.query_hostapis(info["hostapi"])

    if hostapi["name"] != "Core Audio":
        raise PipelineError(f"device {device!r} is not a Core Audio device")

    portaudio_names = [sd.query_devices(index)["name"] for index in hostapi["devices"]]
    position = hostapi["devices"].index(info["index"])
    devices = _core_audio_devices()

    # PortAudio skips the devices it cannot open, so the positions match only if
    # both lists hold the same devices.
    if [name for _, name in devices] == portaudio_names:
        return devices[position][0]

    # Otherwise only a unique name tells the device apart.
    matches = [device_id for device_id, name in devices if name == info["name"]]
    if len(matches) != 1:
        raise PipelineError(f"cannot find device {device!r} ({info['name']!r}) in Core Audio "
                            "to set its volume")
    return matches[0]


# -- volume ------------------------------------------------------------------

class DeviceVolume:
    """The volume of one output device."""

    def __init__(self, device: int | str) -> None:
        device_id = _core_audio_id(device)
        channels = sd.query_devices(device, "output")["max_output_channels"]
        self.device = device

        # The slider macOS shows; older systems serve it only through AudioHardwareService.
        main = [_Property(device_id, PROPERTY_VIRTUAL_MAIN_VOLUME, SCOPE_OUTPUT, ELEMENT_MAIN,
                          ctypes.c_float, service) for service in (False, True)]
        self._controls = next(([control] for control in main if control.settable()), None)

        # Otherwise the device's own volume: one main control, or one per channel.
        if self._controls is None:
            channel_volume = [_Property(device_id, PROPERTY_VOLUME, SCOPE_OUTPUT, element,
                                        ctypes.c_float)
                              for element in range(channels + 1)]   # 0 is the main element
            settable = [control for control in channel_volume if control.settable()]
            self._controls = settable[:1] if channel_volume[0] in settable else settable

        if not self._controls:
            raise PipelineError(f"device {device!r} has no volume macOS can set; set it on the "
                                "speaker itself and leave hardware.speakers.volume out")

        mute = _Property(device_id, PROPERTY_MUTE, SCOPE_OUTPUT, ELEMENT_MAIN, ctypes.c_uint32)
        self._mute = mute if mute.settable() else None

    def get(self) -> float:
        """The volume, from 0 to 1; 0 while muted."""
        if self._mute is not None and self._mute.get():
            return 0.0
        return min(control.get() for control in self._controls)

    def set(self, volume: float) -> None:
        try:
            if self._mute is not None:
                self._mute.set(0)
            for control in self._controls:
                control.set(volume)
        except OSError as exc:
            raise PipelineError(f"cannot set the volume of device {self.device!r}: {exc}") from None

        actual = self.get()
        if abs(actual - volume) > VOLUME_TOLERANCE:
            raise PipelineError(f"device {self.device!r}: volume set to {volume:.2f} but it reads "
                                f"{actual:.2f}")
