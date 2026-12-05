"""Directory context for prompt v2: the fixture's listing, and augmentation that renames
entries and adds distractors so the model learns to read the listing instead of memorising
the fixture. The rename pool never uses a name from the variant fixture (fixture.VARIANT_RENAMES)."""
from __future__ import annotations

import random
import re

from . import sandbox
from .fixture import VARIANT_RENAMES
from .prompts import bfs_entries

_TREE_CACHE: dict[int, dict] = {}


def fixture_tree(variant: int = 0) -> dict:
    if variant in _TREE_CACHE:
        return _TREE_CACHE[variant]
    fx = sandbox.Fixture(variant=variant)
    out = sandbox.run(r"find . -mindepth 1 -maxdepth 2 -not -path './.*' -not -name '.*' -printf '%y\t%P\n'", fx).stdout
    fx.cleanup()
    tree: dict = {}
    for line in sorted(out.splitlines(), key=lambda l: l.count("/")):
        typ, path = line.split("\t", 1)
        parts = path.split("/")
        node = tree
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = {} if typ == "d" else None
    _TREE_CACHE[variant] = tree
    return tree


def fixture_entries(variant: int = 0) -> list[str]:
    return bfs_entries(fixture_tree(variant))


VARIANT_NAMES = {b for _, b in VARIANT_RENAMES}
# Alternatives per top-level directory of the original fixture. None of these appear in VARIANT_NAMES.
RENAME_POOL = {
    "logs": ["log", "applogs", "server-logs", "logdir"],
    "docs": ["doc", "documentation", "handbook", "wiki"],
    "data": ["files", "dataset", "stuff", "inputs"],
    "photos": ["images", "pics", "camera", "gallery"],
    "backup": ["backups", "bak", "archive-old", "snapshots"],
    "config": ["conf", "cfg", "etc-local", "configs"],
    "src": ["source", "project", "app", "lib-src"],
    "repo": ["myrepo", "website", "checkout", "git-project"],
    "tmp": ["temp", "cache-dir", "junk", "build-tmp"],
    "dest": ["out", "output", "target-dir", "export"],
}
DISTRACTORS = ["Downloads/", "Desktop/", "Music/", "notes.md", "todo.txt", "venv/", "node_modules/", "Makefile",
               "README.md", "go.mod", "scripts/", "screenshot.png", "build/", "dist/", "LICENSE", ".env.example",
               "invoices/", "videos/", "games/", "mail/", "report.pdf", "setup.py", "Cargo.toml", "old/"]
CWDS = ["~", "~", "~", "~/work", "~/projects/demo", "/srv/app", "~/data/box", "/home/user"]
for _k, _v in RENAME_POOL.items():
    assert not (set(_v) & VARIANT_NAMES), (_k, set(_v) & VARIANT_NAMES)


def _sub_all(text: str, m: dict[str, str]) -> str:
    if not m:
        return text
    keys = sorted(m, key=len, reverse=True)
    rx = re.compile(r"(?<![\w.-])(" + "|".join(map(re.escape, keys)) + r")(?![\w-])")
    return rx.sub(lambda g: m[g.group(1)], text)


def augment(request: str, command: str, rng: random.Random, p_rename: float = 0.5,
            p_distract: float = 0.5) -> tuple[str, str, str, list[str]]:
    """-> (request, command, cwd, entries), consistently renamed."""
    tree = fixture_tree(0)
    m = {}
    if rng.random() < p_rename:
        for k in rng.sample(sorted(RENAME_POOL), rng.randint(1, 4)):
            m[k] = rng.choice(RENAME_POOL[k])
    entries = [_sub_all(e, m) for e in bfs_entries({m.get(k, k): v for k, v in tree.items()})]
    if rng.random() < p_distract:
        extra = rng.sample(DISTRACTORS, rng.randint(1, 6))
        top = sorted({e for e in entries if "/" not in e.rstrip("/")} | {d for d in extra if not d.startswith(".")})
        rest = [e for e in entries if "/" in e.rstrip("/")]
        entries = top + rest
    return _sub_all(request, m), _sub_all(command, m), rng.choice(CWDS), entries
