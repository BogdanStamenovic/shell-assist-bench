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
out = f"/mnt/windows/sab-export/{name}"
m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
m.save_pretrained(out)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
gguf = f"/mnt/windows/sab-export/{name}-q8_0.gguf"
subprocess.run([sys.executable, "heavy/llama.cpp/convert_hf_to_gguf.py", out, "--outtype", "q8_0", "--outfile", gguf],
               check=True, capture_output=True)
shutil.rmtree(out)
mf = f"heavy/ollama/Modelfile.{name}"
open(mf, "w").write(f'FROM {gguf}\nTEMPLATE "{{{{ .Prompt }}}}"\nPARAMETER stop "<|im_end|>"\nPARAMETER temperature 0\n')
subprocess.run(["ollama", "create", f"sab-{name}", "-f", mf], check=True, capture_output=True)
print("ok", gguf, os.path.getsize(gguf) // 2**20, "MiB")
