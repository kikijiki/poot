"""The shared-box device locks one measured attempt holds, GPU first and then heavy (POOT-1523).

Another lane's build disturbs a timed number and two GPU jobs disturb each other, so a measured attempt takes
`/tmp/poot-gpu.lock` and, inside it, `/tmp/poot-heavy.lock`. The harness takes them itself, per attempt and only after
every wait (quiet host, cooldown) is over: a sweep that waited inside a caller's `flock` blocked every other lane for
hours on 2026-11-07. A caller therefore does not wrap `bench run` in `flock`.
"""

import contextlib
import fcntl
import os
from pathlib import Path

GPU_LOCK = "/tmp/poot-gpu.lock"
HEAVY_LOCK = "/tmp/poot-heavy.lock"
ORDER = (GPU_LOCK, HEAVY_LOCK)


def _read_comm(pid, proc_root):
    try:
        return (Path(proc_root) / str(pid) / "comm").read_text().strip()
    except OSError:
        return None


def _parse_proc_locks(proc_root="/proc"):
    """Parse `/proc/locks` into `{(major, minor, inode): [pid, ...]}`; None when unreadable.

    A process queued on a lock (the `-> ` lines the kernel prints for blocked waiters) does not hold
    it, so it is excluded: a foreign waiter on a lock this run holds is normal, not contention
    (rv1261 Finding 1).
    """
    try:
        text = (Path(proc_root) / "locks").read_text()
    except OSError:
        return None
    by_inode = {}
    for line in text.splitlines():
        parts = line.split()
        # Format: "<id>: <FLOCK|POSIX|OFDLCK> <ADVISORY|MANDATORY> <READ|WRITE> <pid> <maj>:<min>:<ino> <start> <end>"
        # A blocked waiter is printed as "-> <id>: ..." and holds nothing.
        if parts and parts[0] == "->":
            continue
        if len(parts) < 6:
            continue
        try:
            pid = int(parts[4])
            maj_s, min_s, ino_s = parts[5].split(":")
            key = (int(maj_s, 16), int(min_s, 16), int(ino_s))
        except ValueError:
            continue
        by_inode.setdefault(key, []).append(pid)
    return by_inode


def _pid_holds_file(pid, st, proc_root):
    """Confirm whether `pid` has an open descriptor to `(st.st_dev, st.st_ino)`.

    On btrfs, `stat(2)` returns the subvolume's anonymous `st_dev` (`major == 0`) while `/proc/locks` prints
    the superblock's `s_dev` (`major == 0`, different `minor`). Checking `/proc/<pid>/fd` disambiguates
    across unrelated anonymous mounts (e.g. separate tmpfs instances with the same inode number); when `fd`
    cannot be read (another user's process), fall back to trusting the `(major == 0, ino)` match.
    """
    fd_dir = Path(proc_root) / str(pid) / "fd"
    try:
        entries = list(fd_dir.iterdir())
    except PermissionError:
        return True
    except OSError:
        return False
    for entry in entries:
        try:
            fd_st = os.stat(entry)
        except OSError:
            continue
        if fd_st.st_dev == st.st_dev and fd_st.st_ino == st.st_ino:
            return True
    return False


def holders(paths=ORDER, proc_root="/proc"):
    """`{lock_path: [{"pid": int, "comm": str | None}, ...]}` of current advisory lock holders from `/proc/locks`.

    Returns `{path: None}` when `/proc/locks` is unreadable (non-Linux host), and `{path: []}` when the lock file
    does not exist or has no active holder.
    """
    table = _parse_proc_locks(proc_root)
    if table is None:
        return {str(path): None for path in paths}
    by_anon_ino = {}
    for (maj, _min, ino), pids in table.items():
        if maj == 0:
            by_anon_ino.setdefault(ino, []).extend(pids)
    out = {}
    for path in paths:
        key_str = str(path)
        try:
            st = os.stat(path)
        except OSError:
            out[key_str] = []
            continue
        maj, minor, ino = os.major(st.st_dev), os.minor(st.st_dev), st.st_ino
        pids = set(table.get((maj, minor, ino), ()))
        if maj == 0 and ino in by_anon_ino:
            for pid in by_anon_ino[ino]:
                if pid not in pids and pid > 0 and _pid_holds_file(pid, st, proc_root):
                    pids.add(pid)
        out[key_str] = [
            {"pid": pid, "comm": _read_comm(pid, proc_root) if pid > 0 else None}
            for pid in sorted(pids)
        ]
    return out


@contextlib.contextmanager
def held(paths=ORDER):
    """Hold the advisory locks `paths` in the order given (blocking), and release them in reverse."""
    with contextlib.ExitStack() as stack:
        for path in paths:
            handle = stack.enter_context(open(path, "a"))
            fcntl.flock(handle, fcntl.LOCK_EX)
            stack.callback(fcntl.flock, handle, fcntl.LOCK_UN)
        yield
