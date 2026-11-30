#!/usr/bin/env python3
"""Run an observed process tree so its parent test can interrupt the observer with SIGTERM."""

from pathlib import Path
import signal
import sys
import time


HARNESS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS_DIR))

import observer  # noqa: E402
from observer import run_observed  # noqa: E402

# The observer waits this long after signalling its process group before it escalates.
CLEANUP_GRACE_S = 0.2
UPPER_BOUND_S = 120.0
_HOLD_POLL_S = 0.01


def hold_until_second_sigterm(announce):
    """Call `announce`, then return once a SIGTERM has arrived. The handler installed on entry still runs for
    it, and is restored on return.

    A signal handler runs on the main thread, between two instructions of whatever that thread is doing, so
    the one here takes no lock and only appends to a list. A `threading.Event` must not be used: when the
    signal arrives while `wait()` holds the event's non-reentrant lock, `set()` in the handler blocks on it
    for ever. The wait is a short sleep in a loop, so a signal that arrives just before a sleep starts is seen
    when that sleep ends.
    """
    installed = signal.getsignal(signal.SIGTERM)
    received = []

    def note_sigterm(signum, frame):
        installed(signum, frame)
        received.append(signum)

    signal.signal(signal.SIGTERM, note_sigterm)
    try:
        announce()
        deadline = time.monotonic() + UPPER_BOUND_S
        while not received:
            if time.monotonic() >= deadline:
                raise RuntimeError("the second SIGTERM never arrived")
            time.sleep(_HOLD_POLL_S)
    finally:
        signal.signal(signal.SIGTERM, installed)


def main():
    pid_file = Path(sys.argv[1])
    cleanup_marker = Path(sys.argv[2])
    fixture = Path(__file__).with_name("process_tree_fixture.py")
    signal_process_group = observer._signal_process_group
    held = []

    def signal_group_and_hold_cleanup_for_second_sigterm(pgid, signum):
        """Once cleanup has signalled the group, tell the test, then stay in cleanup until a second SIGTERM
        has arrived, so the second signal always lands during cleanup and not after it."""
        signal_process_group(pgid, signum)
        if signum != signal.SIGTERM or held:
            return
        held.append(pgid)  # cleanup signals the runner's group, then the sampler's: hold at the first only
        hold_until_second_sigterm(lambda: cleanup_marker.write_text("terminating", encoding="ascii"))

    observer._signal_process_group = signal_group_and_hold_cleanup_for_second_sigterm
    run_observed(
        [sys.executable, str(fixture), "fork-hold", "--pid-file", str(pid_file)],
        timeout_s=UPPER_BOUND_S,
        interval_s=0.01,
        termination_grace_s=CLEANUP_GRACE_S,
        reader_join_timeout_s=UPPER_BOUND_S,
        sampler_join_timeout_s=UPPER_BOUND_S,
    )


if __name__ == "__main__":
    main()
