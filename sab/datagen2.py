"""Phase-2 training data: (a) requests that do NOT name their path and must be resolved from the
directory listing, (b) hard requests aimed at the failure taxonomy of REPORT.md. Every batch is
answered three times independently (generator + 2 verifiers) so filter2 can keep 2-of-3 majorities,
instead of the 2-of-2 agreement that skewed phase-1 data easy.

Like datagen.py: the generator sees the fixture, man excerpts and SEED tasks only, never the test,
variant or unnamed splits.  usage: python -m sab.datagen2 data/tasks.jsonl
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import sys
from pathlib import Path

from . import ctx
from .datagen import TOOL_MAN, claude, describe_fixture, man_excerpt, parse_jsonl
from .prompts import format_listing

HEAVY = Path(os.environ.get("SAB_HEAVY", "/mnt/offload/shell-assist-bench"))
GEN2 = HEAVY / "data" / "gen2"

HARD_FOCUS = [
    "requests where a near-miss command is easy to write but wrong: list vs extract an archive, print vs edit in place, "
    "lines before vs after a match, count vs list, case-sensitive vs not, numeric vs lexical sort, ascending vs descending, "
    "first vs last N, exact output fields or format; phrase them naturally, the precise requirement stated once",
    "multi-step requests that need two or three tools combined (pipes, xargs -0, find -exec, $(...)), names with spaces, "
    "and less common but real options; casual or indirect phrasing as a non-expert would type it",
]
UNNAMED_FOCUS = (
    "requests that do NOT name the directory or file they are about. Refer to it the way a person would "
    "('my logs', 'the user spreadsheet', 'the project backup', 'my code', 'the web server log', 'my pictures', "
    "'the scratch area', 'the git project'); the user is looking at the directory listing below, so the reference must be "
    "unambiguous given that listing. The command must use the real relative path.")

GEN_PROMPT = """You are generating training data for a small model that turns English requests into ONE bash command line.

The commands are executed in a sandbox, as an ordinary user, current directory = home, on an Arch Linux machine whose home directory looks exactly like this:

<fixture>
{fixture}
</fixture>

The user sees this listing of the current directory (top level, then up to 8 entries per directory):
<listing>
{listing}
</listing>

Tool focus for this batch: **{tool}**. Most commands must use {tool} as the main tool (pipes with other standard tools are fine).
Kind of request for this batch: {focus}

Style examples (do NOT repeat or trivially rephrase them; note they name their paths, which this batch may not):
{examples}

Relevant documentation:
<docs>
{docs}
</docs>

Write {n} NEW, diverse pairs. Rules:
- The request is what a user would type: natural English, varied phrasing and length. Say what output is wanted when it matters.
- The command is a single bash command line, correct for GNU/Linux tools as installed on Arch, that does exactly what the request says and runs successfully on the fixture above. Use relative paths from the home directory. No sudo, no network, no interactive programs, no pagers, nothing that waits for input, nothing that follows logs forever.
- journalctl/systemctl/pacman commands query the system (journal units and boots are listed above; pacman: -Q operations only).
- Prefer correct over clever. Requests must be answerable precisely; no vague goals with many valid outputs.
Output ONLY JSON lines, one object per line, no prose, no code fences:
{{"request": "...", "command": "..."}}
"""

VERIFY_PROMPT = """Translate each English request into ONE bash command line for GNU/Linux on Arch, run as an ordinary user in the home directory described below (current directory = home; use relative paths). No sudo, no network, no pagers, nothing interactive. Requests may refer to files or directories loosely ("my logs"); resolve them from the fixture.

<fixture>
{fixture}
</fixture>

Requests:
{requests}

Output ONLY JSON lines, one per request, in the same order, no prose, no code fences:
{{"i": <number>, "command": "..."}}
"""


def batch(kind: str, tool: str, b: int, fixture: str, listing: str, seeds: list[dict], n: int = 40) -> dict:
    out = GEN2 / f"{kind}-{tool}-{b}.json"
    if out.exists():
        return json.loads(out.read_text())
    focus = UNNAMED_FOCUS if kind == "unnamed" else HARD_FOCUS[b % len(HARD_FOCUS)]
    ex = "\n".join(f"- {s['request']}  ->  {s['refs'][0]}" for s in seeds) or "(none)"
    prompt = GEN_PROMPT.format(fixture=fixture, listing=listing, tool=tool, focus=focus, examples=ex,
                               docs=man_excerpt(tool), n=n)
    pairs = parse_jsonl(claude(prompt, f"gen2:{kind}:{tool}:{b}"))
    pairs = [p for p in pairs if isinstance(p.get("request"), str) and isinstance(p.get("command"), str)]
    reqs = "\n".join(f"{i}. {p['request']}" for i, p in enumerate(pairs))
    for k in (2, 3):
        ver = parse_jsonl(claude(VERIFY_PROMPT.format(fixture=fixture, requests=reqs), f"verify{k}:{kind}:{tool}:{b}"))
        vmap = {v.get("i"): v.get("command") for v in ver}
        for i, p in enumerate(pairs):
            p[f"command{k}"] = vmap.get(i)
    for p in pairs:
        p.update(tool=tool, batch=b, kind=kind)
    d = {"tool": tool, "batch": b, "kind": kind, "pairs": pairs}
    out.write_text(json.dumps(d, indent=1))
    return d


def main():
    GEN2.mkdir(parents=True, exist_ok=True)
    tasks = [json.loads(l) for l in open(sys.argv[1])]
    seeds = [t for t in tasks if t["split"] == "seed"]
    fpath = HEAVY / "data" / "gen" / "fixture_description.txt"
    if not fpath.exists():
        fpath.write_text(describe_fixture())
    fixture = fpath.read_text()
    listing = format_listing(ctx.fixture_entries())
    for tool in TOOL_MAN:
        man_excerpt(tool)
    jobs = [("unnamed", t, 0) for t in TOOL_MAN if t not in ("journalctl", "systemctl", "pacman")]
    jobs += [("hard", t, b) for b in range(2) for t in TOOL_MAN]
    with cf.ThreadPoolExecutor(6) as ex:
        futs = {ex.submit(batch, k, t, b, fixture, listing, [s for s in seeds if s["tool"] == t]): (k, t, b)
                for k, t, b in jobs}
        for f in cf.as_completed(futs):
            k, t, b = futs[f]
            try:
                print(f"{k}-{t}-{b}: {len(f.result()['pairs'])} pairs", flush=True)
            except Exception as e:
                print(f"{k}-{t}-{b}: FAILED {e}", flush=True)


if __name__ == "__main__":
    main()
