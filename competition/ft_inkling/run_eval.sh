#!/usr/bin/env bash
# Judge-ready one-command evaluation entrypoint for ft-inkling on the public Halo image.
# Usage:
#   bash competition/ft_inkling/run_eval.sh --model thinkingmachines/Inkling-2-Mini --split all --seeds 42,43,44 --output_dir /tmp/ft-eval-base
#   bash competition/ft_inkling/run_eval.sh --model <hf_user>/<adapter_repo> --split all --seeds 42,43,44 --output_dir /tmp/ft-eval-sft
#   bash competition/ft_inkling/run_eval.sh --model <hf_user>/<adapter_repo> --split fresh --data_seed 9999 --seeds 42,43,44
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "$PYTHON_BIN" -c "import sigma, sigma.backends.sqlite, re2" >/dev/null 2>&1; then
    echo "Installing pinned pySigma dependencies (pysigma==2.4.0, pysigma-backend-sqlite==2.3.0)..." >&2
    if command -v uv >/dev/null 2>&1; then
        uv pip install --system --quiet "pysigma==2.4.0" "pysigma-backend-sqlite==2.3.0"
    else
        "$PYTHON_BIN" -m pip install --quiet "pysigma==2.4.0" "pysigma-backend-sqlite==2.3.0"
    fi
fi

exec "$PYTHON_BIN" -m competition.ft_inkling.eval_model "$@"
