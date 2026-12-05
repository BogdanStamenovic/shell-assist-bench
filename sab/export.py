"""Merge a LoRA into the base, convert to GGUF q8_0, import into Ollama. The merged safetensors are
deleted afterwards (only the GGUF on /mnt/windows and the Ollama blob remain)."""
import os
import shutil
import subprocess
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base, adapter, name = sys.argv[1:4]
outtype = sys.argv[4] if len(sys.argv) > 4 else "q8_0"
quant = sys.argv[5] if len(sys.argv) > 5 else ""  # e.g. q4_K_M: ollama quantizes the f16 GGUF on import
out = f"/mnt/windows/sab-export/{name}"
m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
m.save_pretrained(out)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
gguf = f"/mnt/windows/sab-export/{name}-{outtype}.gguf"
subprocess.run([sys.executable, "heavy/llama.cpp/convert_hf_to_gguf.py", out, "--outtype", outtype, "--outfile", gguf],
               check=True, capture_output=True)
shutil.rmtree(out)
mf = f"heavy/ollama/Modelfile.{name}"
open(mf, "w").write(f'FROM {gguf}\nTEMPLATE "{{{{ .Prompt }}}}"\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0\n')
r = subprocess.run(["ollama", "create", f"sab-{name}", "-f", mf] + (["-q", quant] if quant else []), capture_output=True, text=True)
print(r.returncode, r.stdout[-300:], r.stderr[-300:])
print("ok", gguf, os.path.getsize(gguf) // 2**20, "MiB")
