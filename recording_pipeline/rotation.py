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
PING_TIMEOUT_S = 2.0
PING_ATTEMPTS = 3


class ServoRotation:
    """Turns the array so that speaker A is at a given DOA (0-180).

    The array is mounted so that speaker A's DOA equals the servo angle;
    speaker B, opposite A, is at that angle + 180 deg.
    """

    def __init__(self, serial_port: str) -> None:
        self.serial_port = serial_port
        self._port = None

    def connect(self) -> None:
        """Connect to the Arduino and check the link with PING.

        Opening the port normally resets the Arduino, which prints READY once
        booted. It does not always reset (for example when the port was not
        closed cleanly), and then no banner comes although the board is
        running, so a missing banner is not an error as long as PING answers.
        """
        log.info("connecting to the Arduino on %s", self.serial_port)

        try:
            self._port = serial.Serial(self.serial_port, BAUD_RATE)
        except serial.SerialException as exc:
            raise PipelineError(f"cannot open serial port {self.serial_port}: {exc}; is the "
                                "Arduino plugged in? List the ports with 'ls /dev/cu.*'") from None

        try:
            self._read_line(BOOT_TIMEOUT_S, "the boot banner")
        except PipelineError:
            log.warning("no READY from the Arduino within %g s; checking whether it is "
                        "already running", BOOT_TIMEOUT_S)

        for _ in range(PING_ATTEMPTS):
            try:
                reply = self._command("PING", PING_TIMEOUT_S)
            except PipelineError:   # no answer, or it booted only now and lost the PING
                continue

            if reply != "OK PONG":
                raise PipelineError(f"unexpected PING reply {reply!r}; is the rotation "
                                    "firmware flashed?")

            log.info("Arduino ready")
            return

        raise PipelineError(f"the Arduino on {self.serial_port} does not answer PING; check "
                            "that the rotation firmware is flashed, then unplug and replug it")

    def set_angle(self, speaker_a_doa_deg: int) -> None:
        """Rotate the servo so that speaker A is at the given DOA (whole degrees)."""
        if speaker_a_doa_deg != int(speaker_a_doa_deg) or not 0 <= speaker_a_doa_deg <= 180:
            raise PipelineError(f"speaker A cannot reach DOA {speaker_a_doa_deg} deg; the "
                                "servo takes whole degrees in [0, 180]")

        servo = int(speaker_a_doa_deg)   # older plans store angles as floats, e.g. 60.0

        log.info("rotating: speaker A to DOA %d deg", servo)
        reply = self._command(f"MOVE {servo}")

        if reply != f"OK {servo}":
            raise PipelineError(f"MOVE {servo} failed: {reply!r}")

    def close(self) -> None:
        if self._port is not None:
            self._port.close()
            self._port = None

    def _command(self, line: str, timeout_s: float = REPLY_TIMEOUT_S) -> str:
        """Send one command and return its reply."""
        if self._port is None:
            raise PipelineError("the rotation platform is not connected")

        self._port.reset_input_buffer()   # drop anything stale, so the reply is ours
        self._port.write(line.encode("ascii") + b"\n")

        reply = self._read_line(timeout_s, f"the reply to {line!r}")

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

