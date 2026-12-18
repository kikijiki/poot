"""Which short prefill passes of the committed results carry enough timed evidence, for every framework (POOT-1529).

A first-token pass under `SHORT_PASS_MS` is a host-launch measurement of a fraction of a second, and an engine can
stall for several seconds right after it loads (llama.cpp's ROCm build does: its GPU kernels that read host-mapped
tensors run hundreds of times slower while the kernel compacts memory). A handful of iterations can all fall in one
such episode. The contract therefore asks every framework the same of a short pass: its timed iterations span at
least `TIMED_WINDOW_S`, or the iterations are flat (spread within `FLAT_SPREAD` of the median over at least
`MIN_FLAT_ITERATIONS` of them), which shows the pass has no episode for a longer window to average out. A point that
is neither is `uncovered`: its median is not evidence yet.

The llama.cpp runner meets the first branch by construction (runners/llamacpp/run.py repeats a short pass for the
window). poot, candle and transformers run three timed iterations, so they meet the second.
"""

SHORT_PASS_MS = 2000.0
TIMED_WINDOW_S = 20.0
FLAT_SPREAD = 0.10
MIN_FLAT_ITERATIONS = 3
# Any short pass (< SHORT_PASS_MS) trying to span TIMED_WINDOW_S needs more than this many timed iterations.
# An uncovered pass above this count (or below MIN_FLAT_ITERATIONS) is not flat-branch jitter: on a quiet host it
# indicates a deterministic runner sizing cap or under-estimation rather than transient noise.
MAX_FLAT_ITERATIONS = int(TIMED_WINDOW_S * 1000.0 / SHORT_PASS_MS)


def coverage(point):
    """`(covered, window_s, spread)` of one committed curve point (`iters` is the timed iteration count, `ttft_ms` the
    summary of their first-token times); None for a pass that is not short."""
    ttft, n = point.get("ttft_ms"), point.get("iters")
    if not isinstance(ttft, dict) or not isinstance(n, int) or not ttft.get("p50"):
        return None
    median = ttft["p50"]
    if median >= SHORT_PASS_MS:
        return None
    window_s = n * median / 1000.0
    spread = (ttft["max"] - ttft["min"]) / median
    flat = n >= MIN_FLAT_ITERATIONS and spread <= FLAT_SPREAD
    return (window_s >= TIMED_WINDOW_S or flat), window_s, spread


def uncovered(runs):
    """Every uncovered short pass in `runs` (see bench.load_runs): (run id, row, point, window_s, spread)."""
    out = []
    for run_id, _, rows in runs:
        for row in rows:
            if row.get("status") != "ok":
                continue
            for point in row.get("curve") or []:
                got = coverage(point)
                if got is not None and not got[0]:
                    out.append((run_id, row, point, got[1], got[2]))
    return out


def uncovered_in_row(row):
    """`[(isl, spread)]` of a freshly measured row's uncovered short passes; the harness discards such an attempt."""
    out = []
    for point in row.get("curve") or []:
        got = coverage(point)
        if got is not None and not got[0]:
            out.append((point["isl"], round(got[2], 3)))
    return out


def is_deterministic_uncovered(point):
    """Whether an uncovered short pass is structurally non-retriable on a quiet host.

    A pass with fewer than `MIN_FLAT_ITERATIONS` can never satisfy the flat branch, and one with more than
    `MAX_FLAT_ITERATIONS` is already running in timed-window mode rather than flat mode, so falling short of
    `TIMED_WINDOW_S` on a quiet host points to a runner sizing cap or mis-estimation rather than one-off jitter.
    """
    got = coverage(point)
    if got is None or got[0]:
        return False
    n = point["iters"]
    return n < MIN_FLAT_ITERATIONS or n > MAX_FLAT_ITERATIONS


def has_deterministic_uncovered(row):
    """Whether `row` has any uncovered short pass that is structurally deterministic on a quiet host."""
    return any(is_deterministic_uncovered(point) for point in row.get("curve") or [])
