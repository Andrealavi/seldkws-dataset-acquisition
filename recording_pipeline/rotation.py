"""Define the rotation class for the Arduino using the servo motor.

The serial protocol is described in
firmware/arduino_rotation/arduino_rotation.ino.
"""

import logging

import serial

from .errors import PipelineError

log = logging.getLogger(__name__)

BAUD_RATE = 115200
BOOT_TIMEOUT_S = 5.0     # bootloader (1-2 s) plus the initial move to 0
REPLY_TIMEOUT_S = 10.0   # a full 180 deg move takes about 6.4 s


class ServoRotation:
    """Turns the array so that speaker A is at a given DOA (0-180).

    The array is mounted so that speaker A's DOA equals the servo angle;
    speaker B, opposite A, is at that angle + 180 deg.
    """

    def __init__(self, serial_port: str) -> None:
        self.serial_port = serial_port
        self._port = None

    def connect(self) -> None:
        """Connects with the Arduino, wait for READY and check the link with PING."""
        try:
            self._port = serial.Serial(self.serial_port, BAUD_RATE)
        except serial.SerialException as exc:
            raise PipelineError(f"cannot open serial port {self.serial_port}: {exc}") from None

        # After connection the Arduino resets, so we have to wait for it to
        # boot again.
        banner = self._read_line(BOOT_TIMEOUT_S, "the boot banner")

        if banner != "READY":
            raise PipelineError(f"expected READY from the Arduino, got {banner!r}")
        reply = self._command("PING")

        if reply != "OK PONG":
            raise PipelineError(f"unexpected PING reply {reply!r}")

    def set_angle(self, speaker_a_doa_deg: float) -> None:
        """Rotates the servo the given angle."""
        if not 0 <= speaker_a_doa_deg <= 180:
            raise PipelineError(f"speaker A cannot reach DOA {speaker_a_doa_deg} deg; "
                                "the servo covers [0,180]")

        servo = round(speaker_a_doa_deg)   # the firmware takes degrees

        if servo != speaker_a_doa_deg:
            log.warning("servo angle %.3f deg rounded to %d deg", speaker_a_doa_deg, servo)

        log.info("rotating: speaker A to DOA %g deg (servo %d deg)", speaker_a_doa_deg, servo)
        reply = self._command(f"MOVE {servo}")

        if reply != f"OK {servo}":
            raise PipelineError(f"MOVE {servo} failed: {reply!r}")

    def close(self) -> None:
        if self._port is not None:
            self._port.close()
            self._port = None

    def _command(self, line: str) -> str:
        """Send one command and return its reply."""
        if self._port is None:
            raise PipelineError("the rotation platform is not connected")

        self._port.reset_input_buffer()   # drop anything stale, so the reply is ours
        self._port.write(line.encode("ascii") + b"\n")

        reply = self._read_line(REPLY_TIMEOUT_S, f"the reply to {line!r}")

        if reply == "READY":
            raise PipelineError("the Arduino reset unexpectedly (power or cable problem)")

        return reply

    def _read_line(self, timeout_s: float, what: str) -> str:
        # On timeout, readline() returns a partial line without the newline.
        self._port.timeout = timeout_s
        raw = self._port.readline()

        if not raw.endswith(b"\n"):
            raise PipelineError(f"timeout after {timeout_s} s waiting for {what}")

        try:
            return raw.decode("ascii").strip()
        except UnicodeDecodeError:
            raise PipelineError(f"garbled serial data while waiting for {what}") from None

