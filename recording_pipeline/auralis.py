#!/usr/bin/env python3
"""Command-line controller and loss-checked downloader for an Auralis recorder."""

from __future__ import annotations

import argparse
import binascii
import re
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

DEFAULT_HOST = "192.168.4.1"
DEFAULT_PORT = 3333
SUPPORTED_SAMPLE_RATES = (8000, 16000, 24000, 32000, 64000, 128000)


class AuralisError(RuntimeError):
    pass


@dataclass(frozen=True)
class DeviceStatus:
    ok: bool
    code: int | None
    recording: bool
    filename: str
    raw: str


@dataclass(frozen=True)
class RemoteFile:
    name: str
    size: int


def normalize_filename(filename: str) -> str:
    """Return a safe FAT short WAV name accepted by the recorder."""
    match = re.fullmatch(r"([A-Za-z0-9_-]{1,8})(?:\.([Ww][Aa][Vv]))?", filename)
    if match is None:
        raise AuralisError(
            "filename must use 1-8 letters, digits, '_' or '-', optionally followed by .WAV")
    return f"{match.group(1).upper()}.WAV"


def parse_status(line: str) -> DeviceStatus:
    fields = line.strip().split(maxsplit=3)
    if len(fields) < 2 or fields[0] not in {"OK", "ERR"}:
        raise AuralisError(f"invalid device reply: {line!r}")
    if fields[1] == "LINK":
        return DeviceStatus(False, None, False, "", line.strip())
    try:
        code = int(fields[1])
    except ValueError as exc:
        raise AuralisError(f"invalid device status code: {fields[1]!r}") from exc
    state = fields[2] if len(fields) >= 3 else "IDLE"
    filename = fields[3] if len(fields) >= 4 else ""
    return DeviceStatus(fields[0] == "OK" and code == 0, code, state == "RECORDING",
                        filename, line.strip())


class AuralisClient:
    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT,
                 timeout: float = 10.0) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self._socket: socket.socket | None = None
        self._stream: BinaryIO | None = None

    def __enter__(self) -> "AuralisClient":
        self._socket = socket.create_connection((self.host, self.port), self.timeout)
        self._socket.settimeout(self.timeout)
        self._stream = self._socket.makefile("rwb", buffering=0)
        return self

    def __exit__(self, *_: object) -> None:
        if self._stream is not None:
            self._stream.close()
        if self._socket is not None:
            self._socket.close()

    @property
    def stream(self) -> BinaryIO:
        if self._stream is None:
            raise AuralisError("client is not connected")
        return self._stream

    def _line(self) -> str:
        data = self.stream.readline(512)
        if not data:
            raise AuralisError("device closed the connection")
        return data.decode("ascii", errors="strict").rstrip("\r\n")

    def command(self, command: str) -> DeviceStatus:
        self.stream.write(command.encode("ascii") + b"\n")
        status = parse_status(self._line())
        if not status.ok:
            raise AuralisError(f"device rejected {command}: {status.raw}")
        return status

    def start(self, filename: str | None = None) -> DeviceStatus:
        command = "START"
        if filename is not None:
            command += f" {normalize_filename(filename)}"
        return self.command(command)

    def stop(self) -> DeviceStatus:
        return self.command("STOP")

    def status(self) -> DeviceStatus:
        return self.command("STATUS")

    def _sample_rate_command(self, sample_rate: int | None = None) -> int:
        command = "RATE" if sample_rate is None else f"RATE {sample_rate}"
        self.stream.write(command.encode("ascii") + b"\n")
        fields = self._line().split()
        if len(fields) == 3 and fields[:2] == ["OK", "RATE"]:
            try:
                return int(fields[2])
            except ValueError as exc:
                raise AuralisError("device sent an invalid sample rate") from exc
        raise AuralisError(f"sample-rate command refused: {' '.join(fields)}")

    def get_sample_rate(self) -> int:
        return self._sample_rate_command()

    def set_sample_rate(self, sample_rate: int) -> int:
        if sample_rate not in SUPPORTED_SAMPLE_RATES:
            choices = ", ".join(str(rate) for rate in SUPPORTED_SAMPLE_RATES)
            raise AuralisError(f"sample rate must be one of: {choices} Hz")
        return self._sample_rate_command(sample_rate)

    def list_files(self) -> list[RemoteFile]:
        self.stream.write(b"LIST\n")
        header = self._line()
        if header != "FILES":
            raise AuralisError(f"file listing refused: {header}")
        files: list[RemoteFile] = []
        while True:
            fields = self._line().split()
            if len(fields) == 2 and fields[0] == "DONE":
                try:
                    expected = int(fields[1])
                except ValueError as exc:
                    raise AuralisError("device sent an invalid file count") from exc
                if expected != len(files):
                    raise AuralisError(
                        f"file count mismatch: received {len(files)}, device reported {expected}")
                return files
            if len(fields) != 3 or fields[0] != "FILE":
                raise AuralisError(f"invalid file-list entry: {' '.join(fields)}")
            try:
                size = int(fields[2])
            except ValueError as exc:
                raise AuralisError("device sent an invalid file size") from exc
            files.append(RemoteFile(fields[1], size))

    def wipe(self) -> int:
        self.stream.write(b"WIPE\n")
        fields = self._line().split()
        if len(fields) != 3 or fields[:2] != ["OK", "WIPED"]:
            raise AuralisError(f"wipe refused: {' '.join(fields)}")
        try:
            return int(fields[2])
        except ValueError as exc:
            raise AuralisError("device sent an invalid deleted-file count") from exc

    def download(self, directory: Path, filename: str | None = None,
                 show_progress: bool = True) -> Path:
        command = "DOWNLOAD"
        if filename is not None:
            command += f" {normalize_filename(filename)}"
        self.stream.write(command.encode("ascii") + b"\n")
        header = self._line().split()
        if len(header) != 3 or header[0] != "FILE":
            raise AuralisError(f"download refused: {' '.join(header)}")
        filename = Path(header[1]).name
        try:
            total = int(header[2])
        except ValueError as exc:
            raise AuralisError("device sent an invalid file size") from exc
        if total < 44:
            raise AuralisError(f"implausible WAV size: {total}")

        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / filename
        partial = destination.with_suffix(destination.suffix + ".part")
        received = 0
        crc = 0
        started = time.monotonic()
        try:
            with partial.open("wb") as output:
                while received < total:
                    chunk = self.stream.read(min(65536, total - received))
                    if not chunk:
                        raise AuralisError("connection ended during download")
                    output.write(chunk)
                    received += len(chunk)
                    crc = binascii.crc32(chunk, crc)
                    if show_progress:
                        elapsed = max(time.monotonic() - started, 0.001)
                        print(f"\r{received / total:6.1%}  {received / 1_048_576:.1f} MiB  "
                              f"{received / elapsed / 1_048_576:.1f} MiB/s",
                              end="", file=sys.stderr)
            trailer = self._line().split()
            if len(trailer) != 2 or trailer[0] != "DONE":
                raise AuralisError(f"missing download trailer: {' '.join(trailer)}")
            expected_crc = int(trailer[1], 16)
            if crc != expected_crc:
                raise AuralisError(
                    f"CRC mismatch: laptop {crc:08x}, device {expected_crc:08x}")
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        finally:
            if show_progress:
                print(file=sys.stderr)
        return destination


def print_status(status: DeviceStatus) -> None:
    state = "recording" if status.recording else "idle"
    suffix = f", latest file {status.filename}" if status.filename else ""
    print(f"Auralis is {state}{suffix}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--output", type=Path, default=Path("recordings"))
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("status")
    start_parser = subparsers.add_parser("start")
    start_parser.add_argument("name", nargs="?",
                              help="recording name (1-8 safe characters; .WAV optional)")
    stop_parser = subparsers.add_parser("stop")
    stop_parser.add_argument("--download", action="store_true")
    download_parser = subparsers.add_parser("download")
    download_parser.add_argument("name", nargs="?",
                                 help="remote filename; defaults to latest recording")
    subparsers.add_parser("list", help="show recordings stored on the SD card")
    rate_parser = subparsers.add_parser(
        "rate",
        help="show or persistently change the audio sample rate",
    )
    rate_parser.add_argument("hz", nargs="?", type=int,
                             help="sample rate in Hz (8000, 16000, 24000, 32000, 64000, or 128000)")
    wipe_parser = subparsers.add_parser("wipe", help="delete every file in RECORD")
    wipe_parser.add_argument("--yes", action="store_true",
                             help="skip the interactive confirmation")
    record_parser = subparsers.add_parser("record")
    record_parser.add_argument("--name",
                               help="recording name (1-8 safe characters; .WAV optional)")
    record_parser.add_argument("--seconds", type=float,
                               help="stop automatically; otherwise wait for Enter")
    record_parser.add_argument(
        "--rate",
        type=int,
        help=(
            "persistently select an 8000, 16000, 24000, 32000, 64000, or 128000 Hz "
            "rate before recording"
        ),
    )
    args = parser.parse_args()

    try:
        with AuralisClient(args.host, args.port, args.timeout) as client:
            if args.action == "status":
                print_status(client.status())
            elif args.action == "start":
                print_status(client.start(args.name))
            elif args.action == "stop":
                print_status(client.stop())
                if args.download:
                    print(f"Saved {client.download(args.output)}")
            elif args.action == "download":
                print(f"Saved {client.download(args.output, args.name)}")
            elif args.action == "list":
                files = client.list_files()
                if not files:
                    print("No recordings found.")
                for remote in files:
                    print(f"{remote.name:<12} {remote.size:>10} bytes")
            elif args.action == "rate":
                rate = (client.get_sample_rate() if args.hz is None
                        else client.set_sample_rate(args.hz))
                print(f"Sample rate: {rate} Hz.")
            elif args.action == "wipe":
                confirmed = args.yes
                if not confirmed:
                    answer = input(
                        "Delete every file in the recorder's RECORD directory? [y/N] ")
                    confirmed = answer.strip().lower() in {"y", "yes"}
                if not confirmed:
                    print("Wipe cancelled.")
                else:
                    print(f"Deleted {client.wipe()} file(s).")
            elif args.action == "record":
                if args.rate is not None:
                    rate = client.set_sample_rate(args.rate)
                    print(f"Sample rate: {rate} Hz.")
                print_status(client.start(args.name))
                if args.seconds is None:
                    input("Press Enter to stop and download... ")
                else:
                    if args.seconds <= 0:
                        raise AuralisError("--seconds must be positive")
                    time.sleep(args.seconds)
                print_status(client.stop())
                print(f"Saved {client.download(args.output)}")
    except (AuralisError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
