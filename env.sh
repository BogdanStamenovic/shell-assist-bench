# source me: keeps every cache off the 97%-full root fs
export SAB_HEAVY=/mnt/offload/shell-assist-bench
export HF_HOME=$SAB_HEAVY/hf UV_CACHE_DIR=$SAB_HEAVY/uv-cache TMPDIR=$SAB_HEAVY/tmp PIP_CACHE_DIR=$SAB_HEAVY/pip-cache
export OLLAMA_HOST=${OLLAMA_HOST:-127.0.0.1:11435}
export PATH=$SAB_HEAVY/venv/bin:$PATH
