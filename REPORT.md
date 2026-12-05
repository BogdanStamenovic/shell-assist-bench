# shell-assist-bench: can a 0.5B local model be a reliable terminal assistant?

An experiment, not a product. A 0.5B model (Qwen2.5-Coder-0.5B-Instruct) with a LoRA turns an English
request into one bash command. Around it sit a deterministic flag checker and, optionally, a second
LoRA acting as a semantic reviewer. Every arm was scored on the same 125 held-out tasks by executing
its command in a sandbox and comparing the result with a reference command.

## Short answer

| Question | Answer (numbers below) |
|---|---|
| Does fine-tuning a 0.5B model work for this? | Yes. 17% → 69% task success on held-out tasks (+52 points, p < 0.0001). |
| Does it beat a general 4B model with man-page retrieval? | On this test, yes: 71% (arm B) vs 54% (qwen3:4b, q8_0), p = 0.002. Most of that gap is one habit of the 4B (next row). |
| Why does the 4B lose? | 11 of its 14 git answers are correct but ignore "in repo" and run in the wrong directory. With that forgiven it would score 62%, still 9 points behind B. |
| Does the deterministic flag checker help? | Barely: +3 tasks over the planner alone (p = 0.25). It catches invented options well, but invented options are only ~2-5% of the planner's output. |
| Does the 0.5B checker model help? | No. It loses 11 tasks and wins 7 against B (p = 0.48), and doubles latency. It "fixes" 48% of already-correct drafts. |
| Is the tuned model just memorising the test filesystem? | Mostly no. On a renamed/re-seeded fixture every arm drops, including the two that never saw the fixture (the 4B drops the most). The tuning gain survives: +51 points originally, +44 on the variant. |
| Laptop speed (CPU only, 4 threads)? | 0.25 s median per answer for the planner, 12 s for the 4B. |
| Is 4-bit worth it? | No. q4_K_M is 1.13× faster at the median and 125 MiB smaller, and loses 7 tasks (89 → 82). |

What the remaining failures are: 28 of B's 36 failures (hand-labelled) are valid commands that do the
wrong thing: `tar x` instead of `tar t`, `sed` without `-i`, `grep -A1` instead of `-B1`, `-n 1`
dropped into a `journalctl` query. The flag checker cannot see these by design, and the 0.5B
reviewer could not fix them either. That is a result about a 0.5B reviewer, not about semantic review
as such; a larger reviewer was not tested.

## The design under test

```
request ──► PLANNER (0.5B + LoRA) ──► draft ──► FLAG CHECKER (script) ──► CHECKER MODEL (0.5B + LoRA 2) ──► command
               ▲                                    │ invented option?            │ OK / FIX: <command>
               └──────── retry with the reason ─────┘ (max 3 planner attempts)    ┘
```

| Arm | What runs |
|---|---|
| A0 | Untuned 0.5B base, same prompt as the planner. Baseline. |
| A | Tuned planner, one shot. |
| B | Planner + flag checker. On rejection the planner retries with the checker's message, max 3 attempts; if all fail, the draft with fewest issues is returned with a warning flag. |
| C | B + checker model. Drafts that pass the flag checker go to the checker model with man-page excerpts for exactly the options used. OK → accept. FIX → the fix is accepted if it passes the flag checker, otherwise the planner retries. |
| R | Reference: qwen3:4b-instruct-2507 (q8_0) with BM25 retrieval of up to 1200 chars of man-page option text. One shot. |
| B2 | B with a richer retry (tried after the main runs, see below). |
| Bq4 | B with the planner quantised to q4_K_M. |

All arms ran through Ollama 0.40 (llama.cpp runner), greedy decoding, raw-mode ChatML prompts
identical to the training format. All models are **q8_0** except the Bq4 row.

## Method

### Task set (`sab/tasks_def.py`, `data/tasks.jsonl`)

172 hand-written tasks across 12 tool groups: find, tar, grep, sed, du/sort, xargs, rsync, git,
journalctl, systemctl, pacman, and text pipes (awk/cut/wc/head/tail). **125 are the held-out test
set.** 47 are a seed/dev split, used for base-model selection and as style examples for the data
generator. Test tasks were never trained on and never shown to the generator.

Each task has a request, one or more reference commands, and a comparison mode:

| Mode | Meaning | Test tasks |
|---|---|---|
| set | stdout compared as a multiset of normalised lines (order-free) | 48 |
| ordered | stdout compared line by line (where the request implies an order) | 35 |
| num | the numbers in stdout compared (tolerant to `wc -l f` vs `wc -l < f`) | 12 |
| state | resulting file tree compared: paths, types, modes, content hashes | 24 |
| equiv | **not executed**: normalised command equivalence (systemctl, which needs a live systemd) | 6 |

Normalisation: whitespace collapsed, leading `./` and trailing `/` on paths dropped, rsync's
timing-dependent `bytes/sec` summary line dropped. Tasks whose artefact bytes are not deterministic
(gzip headers, git commit hashes; 7 test tasks) use a `check` command instead, e.g. `gzip -t x.tar.gz && tar tzf x.tar.gz | sort`.

### Sandbox (`sab/sandbox.py`)

Every command, reference or model-generated, runs inside bubblewrap: `--unshare-all` (no network,
verified with curl and ping), read-only `/usr`, a 256 MB tmpfs home seeded from a deterministic
fixture, a 64 MB per-file size cap, a clean environment, `bash --noprofile --norc`, 10 s timeout.
The real home directory and `/mnt` are not visible (verified).

- **journalctl tasks execute** against a fake journal (5 units, 2 boots, built with
  `systemd-journal-remote`), bound at `/var/log/journal` with a faked machine-id and boot_id.
- **pacman tasks execute** against the real local package database, bound read-only.
- **systemctl tasks (6 of 125) cannot execute** and use command equivalence.

Scoring is deterministic: every final command was scored twice on independently built fixtures,
with zero disagreements over 1245 rows. One flaky task (rsync `-v` output) was found and fixed
before that check, and all rows were rescored.

### Training data (`sab/datagen.py`, `sab/filter.py`)

Generated keylessly with `claude -p --model sonnet --tools ""`. The generator saw a description of
the fixture, the tool's man-page options and the seed tasks, never the test set.

- **120 calls** (60 generate + 60 independent re-answers), 0 failures, 37 min of summed call time.
  My prompts were ~1.19M characters and the outputs ~593k characters (roughly 300k input and 150k
  output tokens, plus Claude Code's own per-call system prompt, which I did not measure).
- Funnel, 2744 raw pairs → **1798** kept:

| Stage | Dropped |
|---|---|
| exact duplicate command | 366 |
| does not execute, or produces nothing | 132 |
| **self-consistency**: an independent second answer to the same request gives a different result when executed | 365 |
| fails the flag checker | 1 |
| leakage vs the test set: command identical to a test reference (47) or request cosine ≥ 0.90 to a test request by bge-m3 (35) | 82 |

  Example of a leakage drop: generated "List every .py file under src." vs test "List every Python
  file under src."

- Kept per tool group (from ~228 raw each): rsync 83%, sed 76%, text 70%, xargs 69%, grep 68%,
  du 67%, journalctl 67%, find 65%, tar 63%, git 57%, pacman 53%, systemctl 49%. The
  self-consistency filter removes harder or more ambiguous requests disproportionately, so the
  training data skews easy, and more so for git, pacman and systemctl.
- 15% of training rows (248) are retry-format: a draft with an injected invented option plus the
  flag checker's message → the correct command.

### Checker-model data (`sab/checker_data.py`)

Drafts to review came from two **cross-fit planners** (each trained on half of the 1798 pairs,
drafting greedy + 2 samples at T=0.7 for the other half's requests) and from semantic mutations of
the reference command (flip `+N`/`-N`, drop a flag, head↔tail, `-name`↔`-iname`, …). Every draft was
labelled by executing it against the pair's command; drafts failing the flag checker were dropped
(672), since the checker model never sees those in arm C. Final: 3243 OK / 4227 FIX rows. A
hand-check of 25 drafts labelled wrong found nearly all genuinely wrong; one was borderline.

### Base model and training (`sab/train.py`)

LoRA r=16, alpha=32, all linear layers, lr 2e-4, effective batch 16, bf16, RTX 4060.

| Adapter | Rows | Epochs | Time | Peak VRAM |
|---|---|---|---|---|
| planner | 2046 | 3 | 5 min | 2.7 GB |
| checker | 7470 | 2 | 36 min | 5.4 GB |

Base selection on the 47 dev tasks: Qwen2.5-0.5B-Instruct 12 → 35 after tuning, Qwen2.5-Coder-0.5B-Instruct
15 → 38. A 3-task gap is noise at n = 47, so this was a **tie**, and Coder was picked by a rule fixed
before the run. The dev tasks were the generator's style examples, so these numbers are close to
in-sample and are not performance claims.

### Statistics

Success rates carry 95% Wilson intervals. Arms are compared with an exact McNemar test on the same
tasks (counts of tasks only X solves / only Y solves). With 125 tasks a single arm's interval is
about ±8 points. **Per-tool numbers (8-16 tasks each) are descriptive only.**

## Results

### Held-out test set, 125 tasks, GPU

| Arm | Quant | Success | 95% CI | + named tool used¹ | Invented option in final² | Model calls / task | Latency p50 / p95 |
|---|---|---|---|---|---|---|---|
| A0 | q8_0 | 21 (16.8%) | 11.3–24.3% | 20 | 9 | 1.00 | 0.062 / 0.119 s |
| A | q8_0 | 86 (68.8%) | 60.2–76.3% | 81 | 6 | 1.00 | 0.050 / 0.089 s |
| **B** | q8_0 | **89 (71.2%)** | 62.7–78.4% | 84 | 2 | 1.06 | 0.053 / 0.095 s |
| C | q8_0 | 85 (68.0%) | 59.4–75.5% | 82 | 2 | 2.10 | 0.099 / 0.216 s |
| R | q8_0 | 67 (53.6%) | 44.9–62.1% | 63 | 4 | 1.00 | 0.304 / 0.657 s |
| B2 | q8_0 | 88 (70.4%) | 61.9–77.7% | 83 | 3 | — | — |
| Bq4 | **q4_K_M** | 82 (65.6%) | 56.9–73.4% | 77 | 2 | 1.05 | 0.050 / 0.096 s |

¹ Success that also uses the tool the request names (e.g. a "use rsync" task solved with `cp -r`
does not count). The outcome-based column is primary. ² Final commands the flag checker rejects;
for B and C those are the warn cases where all 3 attempts failed.

Paired comparisons (exact McNemar):

| X vs Y | only X solves | only Y solves | p |
|---|---|---|---|
| A0 vs A | 5 | 70 | < 0.0001 |
| A vs B | 0 | 3 | 0.25 |
| B vs C | 11 | 7 | 0.48 |
| B vs R | 35 | 13 | 0.002 |
| A vs R | 34 | 15 | 0.009 |
| C vs R | 33 | 15 | 0.013 |
| B vs Bq4 | 12 | 5 | 0.14 |
| B vs B2 | 1 | 0 | 1.0 |

Per tool group (descriptive only, n per group in the header):

| Arm | du 9 | find 16 | git 14 | grep 14 | journalctl 10 | pacman 10 | rsync 8 | sed 10 | systemctl 6 | tar 10 | text 10 | xargs 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 1 | 7 | 0 | 2 | 1 | 0 | 1 | 1 | 3 | 3 | 0 | 2 |
| A | 4 | 12 | 9 | 9 | 7 | 8 | 6 | 7 | 3 | 7 | 8 | 6 |
| B | 4 | 12 | 10 | 9 | 7 | 8 | 6 | 7 | 4 | 8 | 8 | 6 |
| C | 4 | 10 | 10 | 9 | 7 | 6 | 5 | 9 | 4 | 7 | 8 | 6 |
| R | 3 | 12 | **0** | 6 | 5 | 7 | 5 | 7 | 5 | 9 | 4 | 4 |

**R's git 0/14:** R answers "Show the last 3 commits in the repo directory" with `git log --oneline
--max-count=3`, ignoring the directory. Rescored as if prefixed with `cd repo &&`, 11 of the 14 are
correct. R would then be 78/125 (62%), still below B. The as-run number stays the primary one: the
request names the directory.

### Robustness: renamed and re-seeded fixture (99 tasks)

A second fixture with renamed directories and files (src→code, docs→manuals, logs→logfiles,
data→datasets, repo→workspace, …), re-seeded log contents and file bytes, and git author Bob→Dana.
The test tasks were rewritten mechanically with the same map; journalctl/pacman/systemctl tasks
(which do not touch the fixture) were left out, leaving 99. All 99 references validate.

Matched tasks (same 99 task ids on both fixtures):

| Arm | Original fixture | Variant fixture | only original | only variant | McNemar p |
|---|---|---|---|---|---|
| A0 | 17 | 13 | 10 | 6 | 0.45 |
| A | 68 | 57 | 14 | 3 | 0.013 |
| B | 70 | 58 | 15 | 3 | 0.008 |
| C | 68 | 61 | 13 | 6 | 0.17 |
| R | 50 | 35 | 16 | 1 | 0.0003 |

On the variant, A vs R is 35 to 13 (p = 0.002) and B vs C is 3 to 6 (p = 0.51).

Reading: every arm drops, including the two that never saw the fixture (A0, and R, which drops the
most). So the drop is mostly "the variant is harder" (less conventional names like `logfiles`,
`manuals`), not the tuned model having memorised the original filesystem. The tuning gain survives:
A0→A is +51 tasks on the original and +44 on the variant. The caveat: this cannot fully separate
"harder fixture" from "tuned on the original fixture's names"; some of A and B's 11-12-task drop
may be the latter. A cleaner test would retrain on data generated against a different fixture.

### The flag checker (`sab/flagcheck.py`)

It parses the command with bashlex, recurses into pipes, `$(...)`, `find -exec`, `xargs` and
`sudo/env/timeout`, and checks every option against an inventory harvested from each tool's own man
page and `--help` output (harvested inside the sandbox). Special cases: tar's old-style bundles,
find primaries (and `-H/-L/-P` only before the paths), git subcommand pages (the log/show/diff/
rev-list/blame family shares options), pacman options per operation, systemctl verbs.
0.44 ms per check.

| Evaluation | Ground truth | n | Precision | Recall | False rejects |
|---|---|---|---|---|---|
| Injected options into reference commands, first version | the real tool rejects the option when run | 842 | 0.964 | 0.993 | — |
| Same, final version | same | 844 | 0.984 | 0.998 | 0 of 205 reference commands |
| **Training-data commands (out of sample, first version)** | executed | 2378 unique | — | — | **49 of 2378 (2.1%)**: every reject but one was false |
| **Every command the arms produced (out of sample, version used in the runs)** | executed; syntax errors and missing commands count as broken | 703 unique | **0.55** | **0.72** | **2.5%** of valid commands |
| Same 703 after fixing what that run exposed (now in-sample) | same | 703 | 0.81 | 0.77 | 0.9% |

The honest out-of-sample numbers are the bold ones. The in-sample validation (0.98/0.998) was
measured on the commands the checker was debugged against and overstates real-world accuracy. Each
out-of-sample pass found inventory gaps: options mentioned only in prose (`systemctl --no-legend`,
`git diff --staged`), options only in a SYNOPSIS (`git diff --cached`), general options before
pacman's operation, and a parser bug where `find … -empty -exec CMD … \;` treated CMD's flags as
find primaries. The remaining misses are mostly out of scope: `sed 's///'` syntax errors and
missing positional arguments, which a flag checker does not validate. Some are artefacts:
`git rev-parse` silently accepts invented flags, so execution reports no error.

Effect on the arm runs: the runs used the version with the gaps. It falsely rejected `git diff
--staged` (in B, C, B2, Bq4 and the variant) and `git blame --show-signature` (Bq4). Each caused a
retry, and every affected task still ended correct, so no score changed.

In B, the flag checker triggered a retry on 6 of 125 tasks; 3 of those ended correct.

### The checker model

Every draft the checker model judged was also executed to get ground truth.

| | Test (125 judged) | Variant (98 judged) |
|---|---|---|
| correct draft, approved | 47 | 33 |
| correct draft, "fixed" (**false reject**) | 43 (**48%** of correct drafts) | 25 (43%) |
| … of which the rewrite was still correct / broke it | 29 / 14 | 22 / 3 |
| wrong draft, approved (**false approve**) | 9 (**26%** of wrong drafts) | 14 (35%) |
| wrong draft, fixed correctly / fixed wrongly | 7 / 19 | 6 / 20 |

The checker model rewrites heavily. It learned "FIX: <reference>" from data where many wrong drafts
differ from the reference only in form, so it tends to restyle correct commands; usually harmlessly,
sometimes not. It repairs a wrong draft correctly about one time in four. Net: C loses 11 tasks and
wins 7 against B on the test set, and wins 6 / loses 3 on the variant. Neither is significant, and C
costs a second model call on every task (2.1 calls/task, p50 latency 0.10 s vs 0.05 s on GPU,
0.99 s vs 0.25 s on CPU).

### Failure taxonomy

Arm B's 36 failures, **hand-labelled** (by me, not blind to the arm; the automatic rules in
`sab/analyze.py` agreed on 30 of 36):

| Bucket | Count | Examples |
|---|---|---|
| wrong semantics (valid command, wrong meaning) | 28 | `tar xzf` for "list the contents"; `sed` without `-i` for "in place" (2); `git diff --shortstat` for "status in short format"; `journalctl -u sshd -n 1 --since …` |
| syntax / quoting | 3 | `grep -A1 slow query logs/app.log` (unquoted pattern); `find … \| xargs wc -l` on names with spaces |
| wrong tool | 3 | `git log --since=…` for a find task; `find -name '*.todo'` for "files containing TODO"; `sum` (a checksum tool) to sum a column |
| real option, bad value | 1 | `-size -2M` (rounds up to whole MiB, so 1.14 MiB files are excluded) |
| invented option | 1 | `du -s --level=1` (three times, ignoring the retry message) |

Automatic buckets for the other arms (not hand-checked): A: 31 semantics / 5 invented / 3 wrong
tool. R: 45 semantics / 8 wrong tool / 4 invented / 1 bad value. A0: 71 semantics / 25 wrong tool /
6 invented / 2 syntax.

The flag checker can only ever fix the invented-option bucket. After B, that bucket is 1 of 36
failures. The case for a semantic reviewer is the 28: it targets the right bucket, but a 0.5B
reviewer does not fix it.

Borderline scoring calls, all kept as failures: **x05** `chmod u-x` removes only the owner's execute
bit (the request says "the execute permission"); **m08** average printed as `78.88` (`printf %.2f`)
vs `78.875`; **c02** `systemctl list-units --type=service --state=failed` narrows "all failed units"
to services. The rule in equiv mode: a narrower or wider result set than the request asks for is not
equivalent.

### B2: richer retry (post-hoc)

The retry in B is weak: on d04 the planner wrote `du -s --level=1` three times in a row. B2 adds,
on a flag rejection, the 5 documented options of that tool whose man text best matches the request
(BM25), and samples retries at T=0.7. On d04 it surfaced `-d, --max-depth=N` and the planner still
repeated `--level=1`. The dev split could not tune it: only 1 of 47 dev tasks triggers a retry. It
was run once on the test set after the main results were known: 88/125 vs B's 89 (1 to 0, p = 1).
It does not help; the 0.5B planner largely ignores retry feedback.

### Latency and the laptop proxy (CPU only, 4 threads)

**Only 42 of the 125 tasks** (every third test task) were run CPU-only, because the 4B at 4 threads
takes ~12 s per answer. Same Ollama build, `num_gpu=0, num_thread=4`, models warm.

| Arm | Quant | Latency p50 | Latency p95 | Success on these 42 (CPU) | Same 42 on GPU | Finals identical to GPU |
|---|---|---|---|---|---|---|
| A0 | q8_0 | 0.31 s | 0.51 s | 6 | 8 | 36/42 |
| A | q8_0 | 0.25 s | 0.46 s | 26 | 29 | 36/42 |
| B | q8_0 | 0.25 s | 0.44 s | 27 | 30 | 36/42 |
| C | q8_0 | 0.99 s | 2.06 s | 28 | 29 | 33/42 |
| R | q8_0 | 11.6 s | 16.0 s | 26 | 26 | 39/42 |
| Bq4 | q4_K_M | 0.22 s | 0.40 s | 24 | 25 | 35/42 |

CPU and GPU q8_0 kernels are not bit-identical, so 3-9 of 42 finals differ between backends; success
moves by up to 3 tasks.

Throughput microbenchmark (CPU only, 4 threads, the same 20 prompts):

| Model | Prefill tok/s | Generation tok/s |
|---|---|---|
| planner q8_0 | 1085 | 80.8 |
| planner q4_K_M | 839 | 110.0 |
| qwen3:4b-instruct q8_0 | 50.8 | 10.1 |

q4_K_M generates 1.36× faster and prefills 0.77× as fast. For this workload (prompts of ~60-500
tokens, ~15-token answers) that nets out to 1.13× at the median end to end.

### Memory

| Configuration | Where measured | Footprint |
|---|---|---|
| A0 / A / B (one 0.5B q8_0 model) | Ollama, GPU (`/api/ps`) | 567 MiB VRAM |
| A / B | Ollama, CPU-only, runner RSS | 600 MiB |
| **C as run: two merged 0.5B models** | Ollama, GPU / CPU RSS | **1133 MiB VRAM / 1200 MiB RSS** (2 runner processes) |
| **C as designed: one base + planner and checker LoRAs, chosen per request** | llama-server (same llama.cpp engine, built locally), CPU RSS | **661 MiB** (vs 1240 MiB for two merged models in the same server; outputs identical on both probes) |
| R (qwen3:4b q8_0) | Ollama, GPU / CPU RSS | 5033 MiB VRAM / 4463 MiB RSS |
| Bq4 (planner q4_K_M) | Ollama, GPU / CPU RSS | 440 MiB / 475 MiB |

On disk: q8_0 GGUF 506 MiB, q4_K_M 379 MiB, each LoRA as an f16 GGUF 17 MiB. Ollama 0.40 cannot
use LoRA adapters ("LoRA adapters are no longer supported"), which is why arm C ran as two merged
models, and the shared-base number comes from llama-server.

## Phase 2: the current directory in the prompt, harder data (2026-12-05)

Done for [nl2cmd](https://github.com/BogdanStamenovic/nl2cmd), which ships the planner as a zsh widget.
Two changes, trained and evaluated together:

1. **Prompt v2** (`sab/prompts.py: planner_prompt_v2`) adds `Current directory: ~` and a breadth-first
   listing: the top level, then at most 8 entries per directory, 64 entries total, hidden entries left out.
   On the fixture this makes the prompt about 320 tokens instead of about 70.
2. **More, harder data** (`sab/datagen2.py`, `sab/filter2.py`): 33 batches. 9 ask for requests that
   do not name their path ("my logs", "the user spreadsheet"); 24 aim at the failure taxonomy above
   (list vs extract, in place, before vs after, exact output, multi-tool). Each batch was answered three
   times independently (99 keyless `claude -p --model sonnet` calls). A request is kept when **2 of 3**
   answers give the same execution result. Phase 1 required both of 2 to agree, which skewed the data easy.
   Funnel: 1344 raw, 296 duplicates (including against phase-1 data), 58 failed to execute or were empty,
   42 had no majority, 1 failed the flag checker, 36 were dropped for leakage against test, variant and
   unnamed (command equal to a reference, or bge-m3 cosine of 0.90 or more), **911 kept**: 756 where all 3
   agreed, 155 on a 2-of-3 majority. Of the kept pairs, 682 are hard and 249 unnamed-path.
3. **Augmentation** (`sab/ctx.py`): half of all training rows (phase 1 + 2, 2709 pairs) get their
   top-level directories renamed consistently in the request, command and listing, from a pool that
   shares no name with the variant fixture. Distractor entries (`Downloads/`, `go.mod`, ...) and a
   different cwd are mixed in too, so the model has to read the listing rather than memorise the fixture.
   363 retry-format rows bring the total to 3072. Same LoRA recipe as phase 1, maxlen 640, 19 min on the 4060.

**New held-out set, `unnamed` (30 tasks, `sab/tasks_unnamed.py`).** Written by hand before any phase-2
data was generated, and never shown to the generator. No request names its path ("What port is the app
configured to use?", "Pack up all my docs into docs.tar.gz in the backups folder"). Scored like the test
set, with the fixture's listing in the prompt.

| Set | B (v1, no listing) | Bv2 (listing) | only B / only Bv2 | McNemar p |
|---|---|---|---|---|
| test, 125 tasks | 89 | 89 | 8 / 8 | 1.0 |
| variant (renamed fixture), 99 tasks | 58 | 71 | 7 / 20 | 0.019 |
| unnamed, 30 tasks | 4 | 17 | 1 / 14 | 0.001 |

Without the flag checker (one shot): A 86 vs Av2 88 on test, 57 vs 71 on variant.

Reading it:

- **No regression on the test set**, and no measurable gain there either. Each model solves 8 tasks
  the other doesn't. So the harder data did not fix the semantic failures; at n=125 a few tasks either
  way is noise.
- **The variant gain is mostly the listing.** The variant fixture's renamed directories (`logfiles`,
  `manuals`) are now visible in the prompt. That is the point of v2, but it also means that number no
  longer tests "conventional names vs not" in the way phase 1's did.
- **Unnamed paths: 4 → 17 of 30.** v2's 13 failures: wrong file sets (`wc -l docs/*.md` skips
  `guide.TXT`), plausible slips (`backups/` for `backup/`, the wrong rotated log), the same rounding
  call as m08, and a few semantic misses.
- **Correction:** task u04 originally used `num` mode, and the scorer cannot read `252K`, so even the
  verbatim reference failed. It was switched to `set` mode after the first v2 run, and both runs were
  rescored. Before the fix, Bv2 was 16/30. v1's answer fails either way.
- **Cost:** in nl2cmd, warm requests in a small directory take 0.31 s p50 against 0.28 s for v1, and
  0.59 s in a 500-entry directory, where the listing changes with the request and the prompt cache misses.

Limits of this phase: one fixture family again (renames and distractors are synthetic diversity, not
real directories). The unnamed set has 30 tasks, written by the same author. The listing shows only two
levels, and when the listing has no match the model sometimes falls back on fixture names
(`data/users.csv`).

## Reproduce

```
. ./env.sh                                   # caches and venv on /mnt/offload, never on /
python -m sab.tasks_def data/tasks.jsonl && python -m sab.validate_tasks data/tasks.jsonl
python -m sab.validate_flagcheck data/tasks.jsonl results/flagcheck_validation.json
python -m sab.datagen data/tasks.jsonl 5 && python -m sab.filter data/tasks.jsonl
python -m sab.build_sft heavy/data/sft_planner.jsonl
python -m sab.train heavy/base-coder heavy/data/sft_planner.jsonl heavy/ckpt/planner-coder --maxlen 384
python -m sab.checker_data                   # needs the two fold planners, see git log
python -m sab.train heavy/base-coder heavy/data/sft_checker.jsonl heavy/ckpt/checker-coder --maxlen 768 --epochs 2
python -m sab.export heavy/base-coder heavy/ckpt/planner-coder planner     # merge -> GGUF q8_0 -> ollama
python -m sab.arms data/tasks.jsonl heavy/runs/test_gpu.jsonl --arms A0,A,B,C,R,Bq4
python -m sab.rescore heavy/runs/test_gpu.jsonl && python -m sab.analyze heavy/runs/test_gpu.jsonl
# phase 2
python -m sab.tasks_unnamed data/tasks_unnamed.jsonl && python -m sab.validate_tasks data/tasks_unnamed.jsonl
python -m sab.datagen2 data/tasks.jsonl
python -m sab.filter2 data/tasks.jsonl data/tasks_variant.jsonl data/tasks_unnamed.jsonl
python -m sab.build_sft2 heavy/data/sft_planner2.jsonl
python -m sab.train heavy/base-coder heavy/data/sft_planner2.jsonl heavy/ckpt/planner2-coder --maxlen 640
python -m sab.export heavy/base-coder heavy/ckpt/planner2-coder planner2
python -m sab.arms data/tasks.jsonl heavy/runs/test_v2.jsonl --arms Av2,Bv2
python -m sab.arms data/tasks_variant.jsonl heavy/runs/variant_v2.jsonl --arms Av2,Bv2 --variant 1
python -m sab.arms data/tasks_unnamed.jsonl heavy/runs/unnamed_v2.jsonl --arms Av2,Bv2 --split unnamed
```

Code and small data are in this repo. Weights, checkpoints, the generated raw data and the run
files live in `heavy/` (a symlink to `/mnt/offload/shell-assist-bench`) and are not committed. The
torch install is borrowed from another project's venv through a `.pth` overlay (to save ~4 GB on a
full disk); if that venv is rebuilt, rebuild this one.

## Limitations

- **One machine, one fixture family, one author.** All 172 tasks were written by one person (me)
  against one synthetic home directory. The variant fixture tests renaming, not a different kind of
  machine or a different task writer.
- **Small n.** ±8 points per arm at n = 125. A vs B and B vs C are not distinguishable at this size;
  "C doesn't help" means "no evidence it helps, point estimate slightly negative", not "proven
  harmful".
- **Requests name their paths.** Every request says which file or directory it is about. Real users
  say "my logs"; the assistant was never given the directory listing. Real-world success will be
  lower.
- **Outcome-based scoring** accepts any command with the same result (`cp -r` for an rsync task); the
  "named tool used" column partly corrects that. It also rejects defensible variants (rounded
  averages, a narrower systemctl query). Three borderline calls are listed above.
- **systemctl (6 tasks) is scored by command equivalence**, not execution. pacman tasks run against
  this machine's real package list, so they would score differently elsewhere.
- **The training data skews easy.** The self-consistency filter drops requests two independent
  generations disagree on, which is where the hard and ambiguous requests are. git, pacman and
  systemctl lost the most.
- **Same-fixture training.** Training pairs were generated against the same fixture as the test.
  The variant suggests most of the gain is not memorisation, but it cannot rule it out (see the
  caveat there).
- **The flag checker's quality depends on documentation.** Options that exist only in prose or in a
  SYNOPSIS, legacy aliases (`--no-legend`) and subcommand syntax changes (`git config list`) all
  cause false rejects or misses. Each out-of-sample pass found new gaps. Expect ~1-3% false rejects
  on unseen commands.
- **The checker model was tested at one size (0.5B) with one data recipe.** A bigger reviewer, or one
  trained to answer OK unless sure, may behave very differently. Not measured.
- **B2 was evaluated on the test set after the main results were known** (the dev split had one
  retry case). It is reported as a negative result, not a tuned one.
- **Latency is for this box** (Ryzen 5 5600 limited to 4 threads, RTX 4060), and the CPU table
  covers 42 tasks. A real laptop CPU is likely slower per thread.
- **Base selection was a tie** on 47 near-in-sample dev tasks; the Instruct base might do as well.
- **The reference arm R is one configuration** (BM25 over man options, 1200 characters, no tuning of
  its prompt). Its git directory habit costs it 11 tasks; a one-line prompt fix ("run commands from
  the current directory; use `git -C DIR` when a directory is named") might recover them. Not tested.
- Ollama 0.40 could not import Qwen2 safetensors or use LoRAs; the GGUF export went through llama.cpp's
  converter. The exported planner matched HF/transformers on 44 of 47 dev outputs byte for byte
  (39/47 vs 38/47 success).

## Files

| Path | What |
|---|---|
| `sab/sandbox.py`, `sab/fixture.py` | bwrap sandbox, deterministic fixture (+ variant), fake journal |
| `sab/tasks_def.py`, `sab/tasks_variant.py` | task set and the variant rewrite |
| `sab/score.py` | comparison modes and normalisation |
| `sab/flagcheck.py`, `sab/validate_flagcheck.py`, `sab/flagcheck_oos.py` | flag checker and its two evaluations |
| `sab/datagen.py`, `sab/filter.py`, `sab/build_sft.py`, `sab/checker_data.py` | training data |
| `sab/train.py`, `sab/export.py`, `sab/hfgen.py` | LoRA training, GGUF export, HF inference |
| `sab/arms.py`, `sab/rescore.py`, `sab/analyze.py`, `sab/memory.py`, `sab/speedbench.py` | arm runs and measurements |
| `results/` | every number in this report, as JSON |
| `data/` | tasks, filtered training pairs, checker rows, filter and leakage report |
