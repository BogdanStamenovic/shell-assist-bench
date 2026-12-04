"""Mechanically rewrite the TEST tasks for fixture variant 1 (renamed paths, new contents, author Dana).
journalctl/systemctl/pacman tasks don't touch the fixture and are left out."""
import json
import re
import sys

from .fixture import VARIANT_RENAMES

SKIP = {"journalctl", "systemctl", "pacman"}


def sub(text: str) -> str:
    # one pass, longest names first; never inside a longer word or after a dot (*.tmp, .log)
    keys = sorted((a for a, _ in VARIANT_RENAMES), key=len, reverse=True)
    rx = re.compile(r"(?<![\w.-])(" + "|".join(map(re.escape, keys)) + r")(?![\w-])")
    m = dict(VARIANT_RENAMES)
    return rx.sub(lambda g: m[g.group(1)], text)


out = []
for t in map(json.loads, open(sys.argv[1])):
    if t["split"] != "test" or t["tool"] in SKIP:
        continue
    v = dict(t, id=t["id"] + "v", request=sub(t["request"]), refs=[sub(r) for r in t["refs"]],
             check=sub(t["check"]), setup=sub(t["setup"]))
    out.append(v)
with open(sys.argv[2], "w") as f:
    for v in out:
        f.write(json.dumps(v) + "\n")
print(len(out), "variant tasks")
