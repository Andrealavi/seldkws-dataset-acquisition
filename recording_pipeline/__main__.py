"""Command line: plan, record (or resume) and check a dataset."""

import argparse
import logging
import signal
import sys
from pathlib import Path

from .auralis import AuralisClient, AuralisError
from .config import load_config
from .errors import PipelineError
from .onsets import TOLERANCE_S, check_dataset
from .plan import build_plan, iter_recordings, save_plan
from .record import RecordingSession
from .rotation import ServoRotation
from .speakers import build_speakers
from .storage import Storage

log = logging.getLogger("recording_pipeline")


def build_devices(config, four_speakers: bool):
    """Return (rotation, recorder, speakers) as configured in hardware."""
    rotation = ServoRotation(config.serial_port)
    recorder = AuralisClient(config.recorder_host, config.recorder_port)

    return rotation, recorder, build_speakers(config, four_speakers)


def cmd_plan(args) -> int:
    plan = build_plan(load_config(args.config))
    save_plan(plan, args.output)
    count = sum(1 for _ in iter_recordings(plan))

    print(f"Wrote {args.output}: {len(plan['blocks'])} blocks, {count} recordings")

    return 0


def cmd_record(args) -> int:
    config = load_config(args.config)   # only its hardware section is used here
    storage = Storage(args.dataset_dir, args.plan)
    session = RecordingSession(storage, *build_devices(config, args.four_speakers),
                               config.playback_latency_s)

    # First Ctrl-C: stop after the current recording. Second Ctrl-C: abort now.
    def on_sigint(signum, frame):
        if session.stop_requested:
            raise KeyboardInterrupt

        log.warning("stop requested; finishing the current recording (Ctrl-C again to abort)")
        session.stop_requested = True

    previous_handler = signal.signal(signal.SIGINT, on_sigint)

    try:
        finished = session.run()
    except (AuralisError, OSError, ValueError) as exc:   # what the recorder client raises
        raise PipelineError(f"device failure: {exc}") from exc
    finally:
        signal.signal(signal.SIGINT, previous_handler)

    return 0 if finished else 2


def cmd_check(args) -> int:
    # Logic is inverted to match command line boolean values (0 for True, 1 for
    # False).
    return not check_dataset(args.dataset_dir, args.tolerance_ms / 1e3, args.verbose)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m recording_pipeline", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug messages")
    commands = parser.add_subparsers(dest="command", required=True)

    # Plan command. This command is used to create a recording plan that has
    # all information about which samples, distances and DOAs are used for any
    # recording.
    plan = commands.add_parser("plan", help="generate a recording plan")
    plan.add_argument("--config", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.set_defaults(handler=cmd_plan)

    # Record command. This command starts doing the recordings using the given
    # recording plan and configuration file.
    record = commands.add_parser("record", help="record (or resume) a plan")
    record.add_argument("--config", type=Path, required=True)
    record.add_argument("--plan", type=Path, required=True)
    record.add_argument("--dataset-dir", type=Path, required=True)
    record.add_argument("--four-speakers", action="store_true",
                        help="use speakers C and D for every other block")
    record.set_defaults(handler=cmd_record)

    # Check command. This command checks whether the onsets and offsets of the
    # recorded samples match the onset and offset times described in the plan
    # file.
    check = commands.add_parser("check", help="verify the onsets of a recorded dataset")
    check.add_argument("--dataset-dir", type=Path, required=True)
    check.add_argument("--tolerance-ms", type=float, default=TOLERANCE_S * 1e3)
    check.set_defaults(handler=cmd_check)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    try:
        return args.handler(args)
    except PipelineError as exc:
        log.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        log.error("interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main())

