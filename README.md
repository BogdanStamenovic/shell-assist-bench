# shell-assist-bench

An experiment measuring whether a 0.5B local model, LoRA-tuned to turn English requests into bash
commands, can be a reliable terminal assistant, with and without a deterministic flag checker and a
second "checker" LoRA. Everything is scored by executing commands in a bubblewrap sandbox.

**The results, method and limitations are in [REPORT.md](REPORT.md).** Headline: tuning takes the
0.5B model from 17% to 69% on 125 held-out tasks; the flag checker adds ~2 points; the 0.5B checker
model does not help; a general 4B model with man-page retrieval scores 54%.

This is not a usable tool yet, deliberately: whether to build one is the decision these numbers are for.

## Layout

- `sab/`: sandbox, fixture, tasks, scorer, flag checker, data generation, training, arm runner, analysis
- `data/`: task set, filtered training pairs, checker rows, filter/leakage report
- `results/`: every number in the report, as JSON
- `heavy/`: symlink to weights, checkpoints and run files (not committed)

Requires Linux with `bwrap`, Python 3.14, a CUDA torch, Ollama, and `claude` for data generation.
See the Reproduce section of REPORT.md.

## Limitations

See REPORT.md: one synthetic fixture, one task author, n = 125, requests that name their paths.
