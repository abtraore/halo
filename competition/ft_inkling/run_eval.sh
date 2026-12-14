#!/usr/bin/env bash
# Evaluate Inkling-2-Mini on the public Halo 1.3.0 image.
# Usage:
#   bash competition/ft_inkling/run_eval.sh --model thinkingmachines/Inkling-2-Mini --split all --seeds 42,43,44 --output_dir /tmp/ft-eval-base
#   bash competition/ft_inkling/run_eval.sh --model <hf_user>/<adapter_repo> --split all --seeds 42,43,44 --output_dir /tmp/ft-eval-sft
#   bash competition/ft_inkling/run_eval.sh --model <hf_user>/<adapter_repo> --split fresh --data_seed 9999 --seeds 42,43,44
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Overlay the scorer on the image's Python without replacing Halo's system packages.
deps=(pysigma==2.4.0 pysigma-backend-sqlite==2.3.0 google-re2==1.1.20251105 PyYAML==6.0.4)
if "$PYTHON_BIN" -c '
import sys
from importlib.metadata import version
sys.exit(any(version(name) != pin for name, pin in (arg.split("==") for arg in sys.argv[1:])))
' "${deps[@]}" 2>/dev/null; then
    exec "$PYTHON_BIN" -m competition.ft_inkling.eval_model "$@"
fi
exec uv run --no-project --no-config --python "$PYTHON_BIN" --with "$(IFS=,; echo "${deps[*]}")" \
    python -m competition.ft_inkling.eval_model "$@"
