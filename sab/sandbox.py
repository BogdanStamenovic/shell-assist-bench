"""Run an untrusted bash command inside bubblewrap against a fresh fixture copy.

Isolation (every command, reference or model-generated):
- --unshare-all: no network, own pid/ipc/uts/user namespace; --disable-userns.
- /usr, pacman db, fake journal, fixture source: read-only binds.
- The only writable places: a 256 MB tmpfs home (the fixture is copied into it),
  a tmpfs /tmp, and a tiny per-run /out dir for results.
- Clean env (no shell functions or aliases), bash --noprofile --norc.
- Wall-clock timeout; the whole bwrap process group is killed on expiry.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import fixture

HEAVY = Path(os.environ.get("SAB_HEAVY", "/mnt/offload/shell-assist-bench"))
HOME = "/home/user"
MAX_OUT = 200_000

# runs inside the sandbox: copy fixture, run cmd, dump a state manifest of the home
_WRAPPER = r'''
cp -a /fixture/. "$HOME"/ || exit 97
cd "$HOME"
if [ -n "$SAB_SETUP" ]; then bash --noprofile --norc -c "$SAB_SETUP" </dev/null >/dev/null 2>&1; fi
if [ -n "$SAB_CHECK" ]; then
  bash --noprofile --norc -c "$SAB_CMD" </dev/null >/out/cand_stdout 2>/out/stderr; echo $? >/out/rc
  bash --noprofile --norc -c "$SAB_CHECK" </dev/null >/out/stdout 2>/dev/null
else
  bash --noprofile --norc -c "$SAB_CMD" </dev/null >/out/stdout 2>/out/stderr; echo $? >/out/rc
fi
cd "$HOME" && find . -path ./repo/.git -prune -o -printf '%y %m %p\n' 2>/dev/null | LC_ALL=C sort >/out/tree
find . -path ./repo/.git -prune -o -type f -print0 2>/dev/null | LC_ALL=C sort -z | xargs -0 -r sha256sum >/out/sums 2>/dev/null
git -C repo status --porcelain=v1 >/out/gitstate 2>/dev/null; git -C repo log --format=%H%d -n 20 >>/out/gitstate 2>/dev/null
exit 0
'''


@dataclass
class Result:
    rc: int | None
    stdout: str
    stderr: str
    timed_out: bool
    state: str  # hash of the resulting file tree (for mutating tasks)
    seconds: float


class Fixture:
    """One built fixture (work tree + journal); reused across many runs, rebuilt on demand."""

    def __init__(self, base: Path | None = None, variant: int = 0):
        self.variant = variant
        self.base = Path(tempfile.mkdtemp(prefix="sabfix-", dir=base or (HEAVY / "tmp")))
        self.rebuild()

    def rebuild(self):
        for sub in ("work", "journal"):
            shutil.rmtree(self.base / sub, ignore_errors=True)
        now = time.time()
        fixture.build(self.base / "work", now, self.variant)
        fixture.build_journal(self.base / "journal", now)
        (self.base / "etc").mkdir(exist_ok=True)
        (self.base / "etc/passwd").write_text("root:x:0:0::/root:/bin/bash\nuser:x:1000:1000::/home/user:/bin/bash\nalpm:x:976:976::/:/usr/bin/nologin\n")
        (self.base / "etc/group").write_text("root:x:0:\nuser:x:1000:\nalpm:x:976:\n")
        (self.base / "etc/machine-id").write_text(fixture.FAKE_MACHINE_ID + "\n")
        (self.base / "boot_id").write_text(
            f"{fixture.FAKE_BOOT_ID[:8]}-{fixture.FAKE_BOOT_ID[8:12]}-{fixture.FAKE_BOOT_ID[12:16]}-"
            f"{fixture.FAKE_BOOT_ID[16:20]}-{fixture.FAKE_BOOT_ID[20:]}\n")
        self.built = now

    def cleanup(self):
        shutil.rmtree(self.base, ignore_errors=True)


def _bwrap_argv(fx: Fixture, outdir: Path) -> list[str]:
    b = fx.base
    a = ["bwrap", "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent", "--new-session",
         "--uid", "1000", "--gid", "1000", "--hostname", "archbox",
         "--ro-bind", "/usr", "/usr",
         "--symlink", "usr/bin", "/bin", "--symlink", "usr/bin", "/sbin",
         "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
         "--dir", "/etc",
         "--ro-bind", str(b / "etc/passwd"), "/etc/passwd",
         "--ro-bind", str(b / "etc/group"), "/etc/group",
         "--ro-bind", str(b / "etc/machine-id"), "/etc/machine-id",
         "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache",
         "--ro-bind", "/etc/pacman.conf", "/etc/pacman.conf",
         "--ro-bind", "/etc/man_db.conf", "/etc/man_db.conf",
         "--ro-bind-try", "/etc/pacman.d", "/etc/pacman.d",
         "--ro-bind", "/var/lib/pacman", "/var/lib/pacman",
         "--ro-bind", str(b / "journal"), "/var/log/journal",
         "--proc", "/proc",
         "--ro-bind", str(b / "boot_id"), "/proc/sys/kernel/random/boot_id",
         "--dev", "/dev",
         "--size", str(64 << 20), "--tmpfs", "/tmp",
         "--size", str(256 << 20), "--tmpfs", HOME,
         "--ro-bind", str(b / "work"), "/fixture",
         "--bind", str(outdir), "/out",
         "--chdir", "/",
         "--clearenv",
         "--setenv", "PATH", "/usr/local/bin:/usr/bin",
         "--setenv", "HOME", HOME, "--setenv", "USER", "user", "--setenv", "LOGNAME", "user",
         "--setenv", "LANG", "C.UTF-8", "--setenv", "TZ", "UTC", "--setenv", "TERM", "dumb",
         "--setenv", "PAGER", "cat", "--setenv", "SYSTEMD_PAGER", "cat", "--setenv", "GIT_PAGER", "cat",
         "--setenv", "GIT_CONFIG_NOSYSTEM", "1",
         ]
    return a


def run(cmd: str, fx: Fixture, timeout: float = 10.0, setup: str = "", check: str = "") -> Result:
    outdir = Path(tempfile.mkdtemp(prefix="sabout-", dir=fx.base))
    argv = _bwrap_argv(fx, outdir) + ["--setenv", "SAB_CMD", cmd, "--setenv", "SAB_SETUP", setup,
                                      "--setenv", "SAB_CHECK", check, "/usr/bin/bash", "--noprofile", "--norc",
                                      "-c", _WRAPPER]
    t0 = time.monotonic()
    timed_out = False
    p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                         start_new_session=True,
                         preexec_fn=lambda: __import__("resource").setrlimit(
                             __import__("resource").RLIMIT_FSIZE, (64 << 20, 64 << 20)))
    try:
        _, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(p.pid, signal.SIGKILL)
        _, err = p.communicate()
    dt = time.monotonic() - t0

    def rd(n):
        f = outdir / n
        try:
            return f.read_bytes()[:MAX_OUT].decode("utf-8", "replace")
        except FileNotFoundError:
            return ""
    rc_s = rd("rc").strip()
    rc = int(rc_s) if rc_s.lstrip("-").isdigit() else None
    if rc is None and not timed_out and err:
        stderr = err.decode("utf-8", "replace")[:MAX_OUT]
    else:
        stderr = rd("stderr")
    state = hashlib.sha256((rd("tree") + rd("sums") + rd("gitstate")).encode()).hexdigest()
    res = Result(rc, rd("stdout"), stderr, timed_out, state, dt)
    shutil.rmtree(outdir, ignore_errors=True)
    return res
