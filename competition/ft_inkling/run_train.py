"""Rebuild the measured Inkling-Sigma training input in a private directory and run Halo SFT."""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)
_RECIPE = Path(__file__).with_name("configs") / "inkling2-mini-sigma-lora.yaml"
_TRAIN_URL = (
    "https://huggingface.co/datasets/abtraore/ft-inkling-sigma-sft/resolve/"
    "d9ab9cae4919c8b44fad845a06ac85503ef54679/train.jsonl"
)
_REVISION = "8049631c405ae6576f93f445c6b8166f76f5505a"
_SOURCE_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4%2Fultrachat_200k"
    f"&config=default&split=train_sft&offset=5293&length=1&revision={_REVISION}"
)
_MARKER = "[ULTRACHAT_SOURCE_SPAN]"
_MASKED_SHA = "ee1a0c1024a32832e845996a9716538e86224bd54fbe8c958b419718299232d7"
_PROMPT_SHA = "b779e2b89a639b720e6a247cfc0302719c78b394530ae5f3e0bb2d9535972fd8"
_ROW_SHA = "036a83306641920f957bebc2d57105663089a592084fb7bc230f04793f811edf"
_TRAIN_SHA = "8ed7f4583cfb82f269833590ecee18c02af006e5e398dead3cd8d369bd2c7ab6"


def _verify_digest(name: str, data: bytes, expected: str) -> None:
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {name}")


def _load_source_prompt() -> str:
    with urllib.request.urlopen(_SOURCE_URL, timeout=60) as response:
        if response.headers.get("X-Revision") != _REVISION:
            raise ValueError("Unexpected UltraChat revision")
        (entry,) = json.load(response)["rows"]
    if entry["row_idx"] != 5293 or entry["truncated_cells"]:
        raise ValueError("Wrong or incomplete UltraChat source row")
    return entry["row"]["messages"][0]["content"].strip()


def restore_training_file(masked: bytes) -> bytes:
    """Resolve one source pointer without re-querying a teacher or reserializing any JSONL."""
    _verify_digest("masked train.jsonl", masked, _MASKED_SHA)
    prompt = _load_source_prompt()
    _verify_digest("UltraChat prompt", prompt.encode(), _PROMPT_SHA)
    line = masked.splitlines(keepends=True)[118]
    row = json.loads(line)
    user, assistant = row["messages"]
    if row["id"] != "ultrachat-think-5293" or assistant["content"].count(_MARKER) != 1:
        raise ValueError("Unexpected UltraChat pointer")
    left, right = user["content"].split(_MARKER)
    if not prompt.startswith(left) or not prompt.endswith(right):
        raise ValueError("Source text differs outside the omitted span")
    span = prompt[len(left) : len(prompt) - len(right)]
    restored = line.replace(_MARKER.encode(), span.encode())
    _verify_digest("reconstructed UltraChat row", restored, _ROW_SHA)
    data = masked.replace(line, restored, 1)
    _verify_digest("training input", data, _TRAIN_SHA)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, help="Use a local copy of the masked Hub train.jsonl")
    parser.add_argument("--check-only", action="store_true", help="Verify the full input without starting training")
    args = parser.parse_args()
    if args.train_file:
        masked = args.train_file.read_bytes()
    else:
        with urllib.request.urlopen(_TRAIN_URL, timeout=120) as response:
            masked = response.read()
    data = restore_training_file(masked)
    logger.info("Verified training input: SHA-256 %s", _TRAIN_SHA)
    if args.check_only:
        return

    with tempfile.TemporaryDirectory(prefix="inkling-sigma-") as directory:
        root = Path(directory)
        train = root / "train.jsonl"
        train.write_bytes(data)
        recipe = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))
        recipe["dataset"] = [str(train)]
        config = root / "sft.yaml"
        config.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
        subprocess.run(
            [sys.executable, "scripts/training/sft.py", str(config)],
            check=True,
            env={
                **os.environ,
                "PYTHONPATH": ".",
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                "HF_DATASETS_CACHE": str(root / "datasets"),
            },
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
