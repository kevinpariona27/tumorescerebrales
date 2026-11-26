"""Keep Windows from idle-sleeping while another process is alive.

Uses SetThreadExecutionState (the API media players use); no power settings
are changed, and the request ends when this script exits. Closing the lid or
choosing Sleep still suspends the machine.

    .venv\\Scripts\\python.exe scripts\\keep_awake.py --pid 1234
"""

import argparse
import ctypes
import time

import psutil

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def main() -> None:
    parser = argparse.ArgumentParser(description="Prevent idle sleep while a process runs")
    parser.add_argument("--pid", type=int, required=True, help="Process to wait for")
    parser.add_argument("--poll_s", type=float, default=30.0)
    args = parser.parse_args()

    kernel32 = ctypes.windll.kernel32
    if not kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        raise SystemExit("SetThreadExecutionState failed")
    print(f"Keeping the system awake while PID {args.pid} runs", flush=True)
    try:
        while psutil.pid_exists(args.pid):
            time.sleep(args.poll_s)
    finally:
        kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    print(f"PID {args.pid} finished; sleep allowed again", flush=True)


if __name__ == "__main__":
    main()
