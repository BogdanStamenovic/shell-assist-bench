"""transformers/peft inference: one base, optional named LoRA adapters, batched greedy decoding."""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class HF:
    def __init__(self, base: str, adapters: dict[str, str] | None = None, device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = "left"
        m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
        if adapters:
            from peft import PeftModel
            names = list(adapters)
            m = PeftModel.from_pretrained(m, adapters[names[0]], adapter_name=names[0])
            for n in names[1:]:
                m.load_adapter(adapters[n], adapter_name=n)
        self.m = m.eval()
        self.device = device

    @torch.no_grad()
    def generate(self, prompts: list[str], adapter: str | None = None, max_new_tokens=128, batch=32,
                 temperature: float = 0.0) -> list[str]:
        if adapter is not None:
            self.m.set_adapter(adapter)
        ctx = self.m.disable_adapter() if adapter is None and hasattr(self.m, "disable_adapter") else None
        out = []
        try:
            if ctx:
                ctx.__enter__()
            for i in range(0, len(prompts), batch):
                enc = self.tok(prompts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
                kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else dict(do_sample=False)
                g = self.m.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=self.tok.pad_token_id,
                                    eos_token_id=self.tok.convert_tokens_to_ids("<|im_end|>"), **kw)
                out.extend(self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
        finally:
            if ctx:
                ctx.__exit__(None, None, None)
        return out
