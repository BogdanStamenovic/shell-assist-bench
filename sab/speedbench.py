"""CPU-only (num_gpu=0, num_thread=4) tokens/s: same 20 prompts, forced 64-token continuation, per model.
Results are saved after each model so an interruption keeps finished measurements."""
import json
import os
import statistics
import time
import urllib.request

from .memory import stop_all
from .prompts import planner_prompt

H = "http://" + os.environ.get("OLLAMA_HOST", "127.0.0.1:11435")
OUT = "results/cpu_speed_bench.json"
reqs = [json.loads(l)["request"] for l in open("data/train_planner.jsonl")][:20]
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for model in ["sab-planner", "sab-planner-q4", "qwen3:4b-instruct-2507-q8_0"]:
    if model in res:
        continue
    stop_all()
    pe, ge, wall = [], [], []
    for k, q in enumerate([reqs[0]] + reqs):
        body = dict(model=model, prompt=planner_prompt(q) + "Here is a long explanation of the command:\n", raw=True,
                    stream=False, options=dict(temperature=0, num_predict=64, num_gpu=0, num_thread=4, seed=0, stop=[]))
        t = time.perf_counter()
        r = json.loads(urllib.request.urlopen(urllib.request.Request(
            H + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900).read())
        w = time.perf_counter() - t
        if k == 0:
            continue  # warm-up / load
        pe.append(r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9))
        ge.append(r["eval_count"] / (r["eval_duration"] / 1e9))
        wall.append(w)
    res[model] = dict(prefill_tok_s=round(statistics.median(pe), 1), gen_tok_s=round(statistics.median(ge), 1),
                      wall_s_median_64tok=round(statistics.median(wall), 3), n=len(ge))
    json.dump(res, open(OUT, "w"), indent=1)
    print(model, res[model], flush=True)
stop_all()
p, q = res["sab-planner"], res["sab-planner-q4"]
res["q4_over_q8"] = dict(gen=round(q["gen_tok_s"] / p["gen_tok_s"], 2), prefill=round(q["prefill_tok_s"] / p["prefill_tok_s"], 2),
                         wall=round(p["wall_s_median_64tok"] / q["wall_s_median_64tok"], 2))
json.dump(res, open(OUT, "w"), indent=1)
print(res["q4_over_q8"])
