"""Deterministic fixture tree that every task runs against.

Content is fixed; mtimes are set relative to *now* at build time so that
`find -mtime` style tasks behave the same on every run. The tree is built once
per scoring call into a throwaway directory (see sandbox.py).
"""
from __future__ import annotations

import gzip
import io
import os
import random
import subprocess
import tarfile
import time
from pathlib import Path

DAY = 86400
FAKE_MACHINE_ID = "5a6b7c8d9e0f41a2b3c4d5e6f7a8b9c0"
FAKE_BOOT_ID = "0f1e2d3c4b5a49687766554433221100"
OLD_BOOT_ID = "aa11bb22cc33dd44ee55ff6677889900"


def _w(p: Path, text: str | bytes, age_days: float = 1.0, now: float | None = None):
    p.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, str):
        p.write_text(text)
    else:
        p.write_bytes(text)
    t = (now or time.time()) - age_days * DAY
    os.utime(p, (t, t))


def _rand_bytes(seed: int, n: int) -> bytes:
    return random.Random(seed + SEED_OFF).randbytes(n)


ACCESS_IPS = ["10.0.0.5", "10.0.0.7", "192.168.1.20", "172.16.4.2", "10.0.0.5", "203.0.113.9"]
ACCESS_PATHS = ["/", "/index.html", "/api/users", "/api/login", "/static/app.js", "/favicon.ico", "/admin"]
ACCESS_CODES = [200, 200, 200, 304, 404, 500, 200, 301, 403]


def access_log(seed: int, n: int) -> str:
    r = random.Random(seed + SEED_OFF)
    lines = []
    for i in range(n):
        ip = r.choice(ACCESS_IPS)
        path = r.choice(ACCESS_PATHS)
        code = r.choice(ACCESS_CODES)
        size = r.randint(100, 9000)
        lines.append(
            f'{ip} - - [03/Dec/2026:{10 + i // 60:02d}:{i % 60:02d}:{r.randint(0,59):02d} +0000] '
            f'"GET {path} HTTP/1.1" {code} {size} "-" "curl/8.{r.randint(0,9)}"'
        )
    return "\n".join(lines) + "\n"


def app_log(seed: int, n: int) -> str:
    r = random.Random(seed + SEED_OFF)
    lvls = ["INFO", "INFO", "INFO", "DEBUG", "WARN", "ERROR"]
    msgs = {
        "INFO": ["request served", "user login ok", "cache refreshed", "job started", "job finished"],
        "DEBUG": ["db pool size=8", "parsed config", "tick"],
        "WARN": ["slow query took 2.3s", "disk usage at 85%", "retrying connection"],
        "ERROR": ["connection refused to db:5432", "timeout waiting for worker", "failed to parse payload",
                  "permission denied: /var/data"],
    }
    out = []
    for i in range(n):
        lv = r.choice(lvls)
        out.append(f"2026-12-0{1 + i % 3} {8 + i % 10:02d}:{i % 60:02d}:00 [{lv}] {r.choice(msgs[lv])}")
    return "\n".join(out) + "\n"


# Robustness variant (variant=1): same structure, different names, contents and author.
# Only names that never occur inside archives or git-tracked paths are renamed, so the
# references stay meaningful. Applied to requests/refs by tasks_variant.py.
VARIANT_RENAMES = [
    ("project.tar.gz", "bundle.tar.gz"), ("etc.tar", "system.tar"),
    ("access.log", "web.log"), ("app.log", "service.log"), ("error.log", "fail.log"),
    ("users.csv", "people.csv"), ("sales.csv", "orders.csv"), ("numbers.txt", "values.txt"),
    ("words.txt", "terms.txt"), ("app.conf", "server.conf"), ("db.conf", "database.conf"),
    ("nginx.conf", "proxy.conf"), ("main.py", "run.py"), ("guide.TXT", "manual.TXT"),
    ("huge.iso", "image.iso"), ("large.bin", "blob.bin"), ("medium.bin", "chunk.bin"),
    ("src", "code"), ("docs", "manuals"), ("logs", "logfiles"), ("config", "settings"), ("data", "datasets"),
    ("photos", "pictures"), ("backup", "archives"), ("dest", "target"), ("tmp", "scratch"), ("repo", "workspace"),
    ("cache", "stash"), ("Bob", "Dana"),
]
SEED_OFF = 0
AUTHOR2 = ("Bob", "bob@example.com")


def build(root: Path, now: float | None = None, variant: int = 0) -> Path:
    global SEED_OFF, AUTHOR2
    SEED_OFF, AUTHOR2 = (1000, ("Dana", "dana@example.com")) if variant else (0, ("Bob", "bob@example.com"))
    try:
        _build_body(root, now)
        if variant:
            _rename_in_place(root)
    finally:
        SEED_OFF, AUTHOR2 = 0, ("Bob", "bob@example.com")
    return root


def _build_body(root: Path, now: float | None = None) -> Path:
    now = now or time.time()
    w = root
    w.mkdir(parents=True, exist_ok=True)
    W = lambda rel, text, age=1.0: _w(w / rel, text, age, now)  # noqa: E731

    # docs
    W("docs/README.md", "# Project\n\nTODO: write docs\nSee INSTALL.md\n", 40)
    W("docs/INSTALL.md", "Install with make install\nTODO: windows support\n", 12)
    W("docs/notes.txt", "meeting notes\nfoo bar baz\nTODO call alice\nhttp://example.com/old\n", 3)
    W("docs/old notes.txt", "notes with a space in the name\nhttp://example.com/old\n", 90)
    W("docs/CHANGELOG.md", "## 1.2.0\n- fix crash\n## 1.1.0\n- add feature\n## 1.0.0\n- initial\n", 20)
    W("docs/guide.TXT", "UPPERCASE EXTENSION FILE\ncolour colour color\n", 5)
    # src
    W("src/main.py", "import os\nimport sys\n\n# TODO: refactor\ndef main():\n    print('hello')\n\nif __name__ == '__main__':\n    main()\n", 2)
    W("src/util.py", "import json\n\ndef load(p):\n    return json.load(open(p))\n\ndef unused():\n    pass\n", 8)
    W("src/lib/helpers.py", "import re\n# FIXME: slow\ndef slugify(s):\n    return re.sub(r'\\W+', '-', s)\n", 15)
    W("src/lib/__init__.py", "", 15)
    W("src/app.js", "const x = 1;\nconsole.log('debug');\n// TODO: remove log\nfunction f() { return x; }\n", 4)
    W("src/web/index.js", "import React from 'react';\nconsole.log('render');\nexport default () => null;\n", 6)
    W("src/web/style.css", "body { color: red; }\n.btn { color: blue; }\n", 6)
    W("src/core.c", "#include <stdio.h>\nint main(void) { printf(\"hi\\n\"); return 0; }\n", 30)
    W("src/core.h", "#pragma once\nint main(void);\n", 30)
    W("src/build.sh", "#!/bin/sh\nset -e\ncc -o app core.c\n", 30)
    os.chmod(w / "src/build.sh", 0o755)
    _w(w / "src/build.sh", (w / "src/build.sh").read_text(), 30, now)
    # logs
    W("logs/access.log", access_log(1, 240), 0.2)
    W("logs/app.log", app_log(2, 300), 0.1)
    W("logs/error.log", "".join(l + "\n" for l in app_log(3, 120).splitlines() if "[ERROR]" in l or "[WARN]" in l), 0.3)
    W("logs/app.log.1", app_log(4, 200), 9)
    _w(w / "logs/app.log.2.gz", gzip.compress(app_log(5, 150).encode(), mtime=0), 16, now)
    _w(w / "logs/access.log.1.gz", gzip.compress(access_log(6, 120).encode(), mtime=0), 16, now)
    W("logs/empty.log", "", 2)
    # data (real bytes so du sees allocated blocks)
    sizes = {"data/small.bin": 3_000, "data/medium.bin": 600_000, "data/large.bin": 3_500_000,
             "data/huge.iso": 12_000_000, "data/archive/old1.bin": 1_200_000, "data/archive/old2.bin": 250_000}
    for i, (rel, n) in enumerate(sizes.items()):
        _w(w / rel, _rand_bytes(i, n), 10 + i * 20, now)
    csv = "id,name,city,score\n" + "".join(
        f"{i},{n},{c},{s}\n" for i, (n, c, s) in enumerate(
            [("alice", "Belgrade", 91), ("bob", "Novi Sad", 78), ("carol", "Belgrade", 85), ("dave", "Nis", 62),
             ("erin", "Novi Sad", 99), ("frank", "Belgrade", 55), ("grace", "Nis", 73), ("heidi", "Kragujevac", 88)], 1))
    W("data/users.csv", csv, 7)
    W("data/sales.csv", "date,amount\n2026-11-01,120\n2026-11-02,80\n2026-11-03,200\n2026-11-04,80\n", 7)
    W("data/numbers.txt", "".join(f"{n}\n" for n in [5, 3, 9, 3, 12, 7, 5, 1, 9, 9]), 7)
    W("data/words.txt", "apple\nbanana\napple\ncherry\nbanana\napple\ndate\n", 7)
    # config
    W("config/app.conf", "# app config\nport=8080\nhost=localhost\ndebug=true\nworkers=4\n", 25)
    W("config/db.conf", "# db config\nhost=db.internal\nport=5432\nuser=admin\npassword=hunter2\n", 25)
    W("config/nginx.conf", "server {\n    listen 80;\n    server_name example.com;\n    root /var/www;\n}\n", 60)
    W("config/.env", "API_KEY=abc123\nDEBUG=false\n", 25)
    # photos / misc names
    for i, n in enumerate(["IMG_001.jpg", "IMG_002.JPG", "holiday photo.jpg", "scan.png", "diagram.svg"]):
        _w(w / "photos" / n, _rand_bytes(100 + i, 20_000 + i * 15_000), 100 + i * 50, now)
    (w / "photos/empty_dir").mkdir(parents=True, exist_ok=True)
    (w / "tmp/cache/a").mkdir(parents=True, exist_ok=True)
    (w / "tmp/cache/b").mkdir(parents=True, exist_ok=True)
    W("tmp/cache/a/x.tmp", "x", 45)
    W("tmp/cache/b/y.tmp", "y", 2)
    W("tmp/scratch.tmp", "", 50)
    W("tmp/build.o", "obj", 50)
    W(".hidden/secret.txt", "hidden file\n", 5)
    W("dest/.keep", "", 5)
    W(".gitconfig", "[user]\n\tname = User\n\temail = user@example.com\n[init]\n\tdefaultBranch = main\n", 60)
    # archives
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel, data in [("project/README", b"archived readme\n"), ("project/src/a.c", b"int a;\n"),
                          ("project/src/b.c", b"int b;\n"), ("project/notes.txt", b"archived notes\n")]:
            ti = tarfile.TarInfo(rel)
            ti.size = len(data)
            ti.mtime = 1764000000
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
    _w(w / "backup/project.tar.gz", buf.getvalue(), 30, now)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for rel, data in [("etc/hosts", b"127.0.0.1 localhost\n"), ("etc/fstab", b"# fstab\n")]:
            ti = tarfile.TarInfo(rel)
            ti.size = len(data)
            ti.mtime = 1764000000
            tf.addfile(ti, io.BytesIO(data))
    _w(w / "backup/etc.tar", buf.getvalue(), 30, now)
    # git repo with deterministic history
    repo = w / "repo"
    repo.mkdir(exist_ok=True)
    env = {"PATH": "/usr/bin", "HOME": str(w), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
           "GIT_AUTHOR_NAME": "Alice", "GIT_AUTHOR_EMAIL": "alice@example.com",
           "GIT_COMMITTER_NAME": "Alice", "GIT_COMMITTER_EMAIL": "alice@example.com", "TZ": "UTC"}

    def g(*args, date=None, author=None):
        e = dict(env)
        if date:
            e["GIT_AUTHOR_DATE"] = e["GIT_COMMITTER_DATE"] = date
        if author:
            e["GIT_AUTHOR_NAME"], e["GIT_AUTHOR_EMAIL"] = author
        subprocess.run(["git", *args], cwd=repo, env=e, check=True, capture_output=True)

    g("init", "-q", "-b", "main")
    commits = [
        ("README.md", "# demo\n", "Initial commit", "2026-11-01T10:00:00", None),
        ("app.py", "print('v1')\n", "Add app", "2026-11-02T11:00:00", None),
        ("app.py", "print('v2')\n", "Fix bug in app", "2026-11-05T09:30:00", AUTHOR2),
        ("lib.py", "def f(): pass\n", "Add lib", "2026-11-10T14:00:00", AUTHOR2),
        ("README.md", "# demo\n\nusage: run app\n", "Update docs", "2026-11-20T16:45:00", None),
    ]
    for f, content, msg, date, author in commits:
        (repo / f).write_text(content)
        g("add", f)
        g("commit", "-q", "-m", msg, date=date, author=author)
        if msg == "Add app":
            g("tag", "v0.1")
    g("tag", "v0.2")
    g("branch", "feature-login")
    g("branch", "hotfix")
    (repo / "app.py").write_text("print('v3 wip')\n")
    (repo / "notes.txt").write_text("untracked\n")
    return w


def _rename_in_place(root: Path):
    ren = {a: b for a, b in VARIANT_RENAMES if a != "Bob"}
    for p in sorted(root.rglob("*"), key=lambda x: -len(x.parts)):  # deepest first
        rel = p.relative_to(root)
        if rel.parts[0] == "repo" and len(rel.parts) > 1:
            continue  # git-tracked content keeps its names
        new = ren.get(p.name)
        if new is None and not p.is_dir():
            for k, v in ren.items():
                if "." in k and p.name.startswith(k + "."):  # app.log.1, app.log.2.gz
                    new = v + p.name[len(k):]
                    break
        if new:
            st = p.lstat()
            q = p.with_name(new)
            p.rename(q)
            os.utime(q, (st.st_atime, st.st_mtime))


def _journal_export(entries) -> bytes:
    out = []
    for e in entries:
        for k, v in e.items():
            out.append(f"{k}={v}")
        out.append("")
    return ("\n".join(out) + "\n").encode()


def build_journal(dest_dir: Path, now: float | None = None) -> Path:
    """Write a fake system journal (machine id FAKE_MACHINE_ID) into dest_dir/<machine-id>/.

    Two boots: an old one 2 days ago and the "current" one (FAKE_BOOT_ID, bound over
    /proc/sys/kernel/random/boot_id inside the sandbox).
    """
    now = now or time.time()
    r = random.Random(7)
    units = {
        "nginx.service": ["started", "reload signal received", "upstream timed out", "connect() failed (111: Connection refused)"],
        "sshd.service": ["Accepted publickey for bob", "Failed password for root from 203.0.113.9", "Connection closed by 10.0.0.7"],
        "docker.service": ["API listen on /run/docker.sock", "container died", "OOM killed container"],
        "cron.service": ["(root) CMD (backup.sh)", "pam_unix(crond:session): session opened"],
        "postgresql.service": ["database system is ready", "FATAL: password authentication failed", "checkpoint complete"],
    }
    prio_for = lambda m: 3 if any(k in m for k in ("failed", "Failed", "FATAL", "OOM", "died", "refused", "timed out")) else 6  # noqa: E731
    entries = []
    seq = 0
    for boot, start_age, n in [(OLD_BOOT_ID, 2 * DAY + 3600, 60), (FAKE_BOOT_ID, 5 * 3600, 140)]:
        t0 = now - start_age
        for i in range(n):
            unit = r.choice(list(units))
            msg = r.choice(units[unit])
            ts = int((t0 + i * 120) * 1_000_000)
            seq += 1
            entries.append({
                "__CURSOR": f"s=0;i={seq}", "__REALTIME_TIMESTAMP": ts, "__MONOTONIC_TIMESTAMP": i * 120_000_000,
                "_BOOT_ID": boot, "_MACHINE_ID": FAKE_MACHINE_ID, "_HOSTNAME": "archbox",
                "_SYSTEMD_UNIT": unit, "SYSLOG_IDENTIFIER": unit.split(".")[0], "PRIORITY": prio_for(msg),
                "_TRANSPORT": "journal", "MESSAGE": msg, "_PID": 100 + list(units).index(unit),
            })
    mdir = dest_dir / FAKE_MACHINE_ID
    mdir.mkdir(parents=True, exist_ok=True)
    out = mdir / "system.journal"
    if out.exists():
        out.unlink()
    subprocess.run(["/usr/lib/systemd/systemd-journal-remote", "-o", str(out), "-"],
                   input=_journal_export(entries), check=True, capture_output=True)
    return dest_dir


if __name__ == "__main__":
    import sys
    p = Path(sys.argv[1])
    build(p / "work")
    build_journal(p / "journal")
    print(p)
