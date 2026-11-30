#!/usr/bin/env python3
"""Send SIGTERM at every instruction boundary of the SIGTERM driver's hold, one forked process per boundary.

A real second SIGTERM lands wherever the driver happens to be once it has announced the hold, so a hang in one
of those places shows up about once in many runs. This covers them in order instead: process N raises SIGTERM
after the hold has executed N more instructions. Exits 0 when every hold returned and ran the handler that was
installed before it.

It is a program of its own because it forks, which a test process with running threads must not do.
"""

import faulthandler
import os
import signal
import sys

from sigterm_driver import hold_until_second_sigterm

# Enough to cover the way into the wait and several turns of the wait itself.
BOUNDARIES = 120
# A hold that has not returned by then is blocked: its stacks are printed and its process exits. The bound is
# under the calling test's, so the stacks reach the test's failure message.
HOLD_BOUND_S = 60.0


def sigterm_after(instructions):
    """An `announce` callback that raises SIGTERM once its caller has executed `instructions` more
    instructions, counting those of the functions it calls."""
    remaining = instructions

    def trace(frame, event, _arg):
        nonlocal remaining
        frame.f_trace_opcodes = True
        if event == "opcode":
            if remaining == 0:
                sys.settrace(None)
                # The handler runs here, inside the instruction stream of the traced thread.
                signal.raise_signal(signal.SIGTERM)
                return None
            remaining -= 1
        return trace

    def announce():
        caller = sys._getframe(1)
        caller.f_trace = trace
        caller.f_trace_opcodes = True
        sys.settrace(trace)

    return announce


def hold_in_child(boundary):
    faulthandler.dump_traceback_later(HOLD_BOUND_S, exit=True)
    handled = []
    signal.signal(signal.SIGTERM, lambda signum, _frame: handled.append(signum))
    hold_until_second_sigterm(sigterm_after(boundary))
    if handled != [signal.SIGTERM]:
        raise AssertionError(f"the handler installed before the hold saw {handled}")


def main():
    for boundary in range(BOUNDARIES):
        child = os.fork()
        if child == 0:
            status = 1
            try:
                hold_in_child(boundary)
                status = 0
            except BaseException:
                sys.excepthook(*sys.exc_info())
            finally:
                os._exit(status)
        _, wait_status = os.waitpid(child, 0)
        if wait_status != 0:
            sys.exit(f"the hold failed with SIGTERM raised {boundary} instructions after its announcement")


if __name__ == "__main__":
    main()
