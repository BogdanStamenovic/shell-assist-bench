"""Minimal LoRA SFT: loss on completion tokens only. Input jsonl rows: {"prompt": str, "completion": str}.

usage: python -m sab.train BASE_DIR data.jsonl OUT_DIR [--epochs 3] [--lr 2e-4] [--rank 16] [--maxlen 512]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("data")
    ap.add_argument("out")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--micro", type=int, default=4, help="micro-batch; gradients accumulate to --batch")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).cuda()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()

    rows = [json.loads(l) for l in open(a.data)]
    ex = []
    for r in rows:
        p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(r["completion"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
        ids = (p + c)[: a.maxlen]
        lab = ([-100] * len(p) + c)[: a.maxlen]
        ex.append((ids, lab))
    steps_per_epoch = math.ceil(len(ex) / a.batch)
    total = int(steps_per_epoch * a.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, total // 20)) * max(0.0, 1 - s / max(1, total)))
    model.train()
    t0 = time.time()
    step = 0
    log = []
    while step < total:
        random.shuffle(ex)
        for i in range(0, len(ex), a.batch):
            if step >= total:
                break
            b = ex[i:i + a.batch]
            L = max(len(x[0]) for x in b)
            ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in b]).cuda()
            lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in b]).cuda()
            att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in b]).cuda()
            # micro-batches: the 151k-vocab logits of a full batch don't fit in 8 GB.
            # loss is averaged per micro-batch, then weighted by its share of target tokens.
            ntok = (lab[:, 1:] != -100).sum()
            for s0 in range(0, len(b), a.micro):
                part = slice(s0, s0 + a.micro)
                l = model(input_ids=ids[part], attention_mask=att[part], labels=lab[part]).loss
                w = (lab[part][:, 1:] != -100).sum() / ntok
                (l * w).backward()
                loss = l
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total:
                log.append(dict(step=step, loss=round(loss.item(), 4), sec=round(time.time() - t0, 1)))
                print(log[-1], flush=True)
    model.save_pretrained(a.out)
    json.dump(dict(args=vars(a), n=len(ex), steps=total, seconds=round(time.time() - t0, 1), log=log,
                   peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2)),
              open(f"{a.out}/train_log.json", "w"), indent=1)


if __name__ == "__main__":
    main()
