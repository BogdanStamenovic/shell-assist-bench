"""Memory footprint per arm.

1. Ollama (the runtime the arms ran on): load each arm's models, read /api/ps (size, size_vram);
   in CPU-only mode also the RSS of the runner processes.
2. llama-server (same llama.cpp engine, built locally, CPU): the design's real deployment shape,
   ONE q8_0 base + planner and checker LoRAs chosen per request, vs two merged models.
   Also checks that per-request LoRA output equals the merged model's output.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request

from .arms import MODELS, Ollama
from .prompts import PLANNER_SYS, chatml, checker_prompt, planner_prompt

OLLAMA = "http://" + os.environ.get("OLLAMA_HOST", "127.0.0.1:11435")
EXP = "/mnt/windows/sab-export"
SERVER = "heavy/llama.cpp/build/bin/llama-server"


def get(url):
    return json.loads(urllib.request.urlopen(url, timeout=60).read())


def post(url, body):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(),
                                                                    {"Content-Type": "application/json"}), timeout=900).read())


def rss_mib(pids):
    tot = 0
    for p in pids:
        try:
            for line in open(f"/proc/{p}/status"):
                if line.startswith("VmRSS:"):
                    tot += int(line.split()[1])
        except FileNotFoundError:
            pass
    return round(tot / 1024)


def runner_pids():
    out = subprocess.run(["pgrep", "-f", "ollama runner"], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out]


def stop_all():
    for m in get(OLLAMA + "/api/ps").get("models", []):
        subprocess.run(["ollama", "stop", m["name"]], capture_output=True)
    time.sleep(2)


def ollama_arm(models, cpu):
    stop_all()
    ol = Ollama(cpu=cpu)
    for m in models:
        ol.gen(MODELS[m], chatml(PLANNER_SYS, "list files"))
    time.sleep(1)
    ps = get(OLLAMA + "/api/ps")["models"]
    return dict(models=[MODELS[m] for m in models],
                size_mib=round(sum(x["size"] for x in ps) / 2**20),
                vram_mib=round(sum(x.get("size_vram", 0) for x in ps) / 2**20),
                runner_rss_mib=rss_mib(runner_pids()) if cpu else None)


def llama_server(args, port):
    p = subprocess.Popen([SERVER, "--port", str(port), "-t", "4", "-c", "2048", "-np", "1", "--no-webui"] + args,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if get(f"http://127.0.0.1:{port}/health").get("status") == "ok":
                return p
        except Exception:
            time.sleep(0.5)
    p.kill()
    raise RuntimeError("llama-server did not start")


def complete(port, prompt, lora=None):
    body = dict(prompt=prompt, n_predict=64, temperature=0, stop=["<|im_end|>"], cache_prompt=False)
    if lora is not None:
        body["lora"] = lora
    t0 = time.perf_counter()
    r = post(f"http://127.0.0.1:{port}/completion", body)
    return r["content"], time.perf_counter() - t0


def main():
    res = {}
    arms = {"A0": ["base"], "A": ["planner"], "B": ["planner"], "C": ["planner", "checker"], "R": ["ref"],
            "Bq4": ["planner_q4"]}
    for cpu in (False, True):
        for a, ms in arms.items():
            res[f"ollama_{'cpu' if cpu else 'gpu'}_{a}"] = ollama_arm(ms, cpu)
            print(a, cpu, res[f"ollama_{'cpu' if cpu else 'gpu'}_{a}"], flush=True)
    stop_all()
    # shared base + 2 adapters vs two merged models (llama-server, CPU, 4 threads)
    probes = [planner_prompt("Show the last 20 lines of logs/app.log."),
              checker_prompt("Count ERROR lines in logs/app.log.", "grep -c ERROR logs/app.log", "[grep] -c, --count ...")]
    s = llama_server(["-m", f"{EXP}/coder-base-q8_0.gguf", "--lora", f"{EXP}/lora-planner-f16.gguf",
                      "--lora", f"{EXP}/lora-checker-f16.gguf", "--lora-init-without-apply"], 18091)
    try:
        outs = []
        for k, pr in enumerate(probes):
            sel = [{"id": 0, "scale": 1.0 if k == 0 else 0.0}, {"id": 1, "scale": 0.0 if k == 0 else 1.0}]
            outs.append(complete(18091, pr, sel))
        time.sleep(1)
        res["llamaserver_shared_base_2_loras"] = dict(rss_mib=rss_mib([s.pid]),
                                                      outputs=[o for o, _ in outs], secs=[round(t, 3) for _, t in outs])
    finally:
        s.kill()
        s.wait()
    merged = {}
    for name, port, k in (("planner", 18092, 0), ("checker", 18093, 1)):
        p = llama_server(["-m", f"{EXP}/{name}-q8_0.gguf"], port)
        try:
            o, t = complete(port, probes[k])
            merged[name] = dict(rss_mib=rss_mib([p.pid]), output=o, secs=round(t, 3))
        finally:
            p.kill()
            p.wait()
    res["llamaserver_two_merged"] = dict(merged, rss_sum_mib=sum(v["rss_mib"] for v in merged.values()))
    res["lora_output_matches_merged"] = [res["llamaserver_shared_base_2_loras"]["outputs"][k] == merged[n]["output"]
                                         for k, n in ((0, "planner"), (1, "checker"))]
    res["file_sizes_mib"] = {f: round(os.path.getsize(f"{EXP}/{f}") / 2**20) for f in sorted(os.listdir(EXP))}
    json.dump(res, open("results/memory.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("ollama")}, indent=1))


if __name__ == "__main__":
    main()
