"""Prepare a clean, open-licensed general-capability preservation JSONL mix for ft-inkling SFT."""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

from competition.ft_inkling.check_contamination import audit_dataset, scan_text_for_secrets_and_pii

logger = logging.getLogger(__name__)

_GSM8K_FINAL_RE = re.compile(r"####\s*([^\n]+)")
_HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict[str, Any]]:
    """Fetch rows from the Hugging Face Datasets Server JSON API without extra dependencies."""
    url = f"{_HF_ROWS_URL}?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    req = urllib.request.Request(url, headers={"User-Agent": "ft-inkling-dataset-builder/1.0"})
    with urllib.request.urlopen(req, timeout=45.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return [entry["row"] for entry in body.get("rows", [])]


def _build_ultrachat_rows(target: int, seed: int) -> list[dict[str, Any]]:
    """Fetch single-turn and two-turn clean conversations from HuggingFaceH4/ultrachat_200k (MIT)."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    offset = rng.randint(0, 5000)
    batch_size = 100
    attempts = 0
    while len(rows) < target and attempts < 12:
        attempts += 1
        fetched = _fetch_hf_rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", offset, batch_size)
        offset += batch_size
        if not fetched:
            break
        for idx, raw in enumerate(fetched):
            msgs = raw.get("messages") or []
            if len(msgs) < 2:
                continue
            # Keep compact 1-turn or 2-turn exchanges under ~2,500 chars to match packing budget.
            trimmed = msgs[:4] if len(msgs) >= 4 else msgs[:2]
            if trimmed[-1].get("role") != "assistant":
                trimmed = trimmed[:-1]
            if len(trimmed) < 2:
                continue
            joined = "\n".join(str(m.get("content") or "") for m in trimmed)
            if len(joined) > 3500 or len(joined) < 40:
                continue
            if scan_text_for_secrets_and_pii(joined):
                continue
            clean_msgs = [{"role": str(m["role"]), "content": str(m["content"]).strip()} for m in trimmed]
            rows.append(
                {
                    "id": f"ultrachat-{offset - batch_size + idx}",
                    "source": "HuggingFaceH4/ultrachat_200k@train_sft",
                    "messages": clean_msgs,
                }
            )
            if len(rows) >= target:
                break
    return rows


def _build_gsm8k_rows(target: int, seed: int) -> list[dict[str, Any]]:
    """Fetch math reasoning rows from openai/gsm8k (MIT) preserving reasoning_content for Inkling-2-Mini."""
    rng = random.Random(seed + 17)
    rows: list[dict[str, Any]] = []
    offset = rng.randint(0, 2000)
    batch_size = 100
    attempts = 0
    while len(rows) < target and attempts < 8:
        attempts += 1
        fetched = _fetch_hf_rows("openai/gsm8k", "main", "train", offset, batch_size)
        offset += batch_size
        if not fetched:
            break
        for idx, raw in enumerate(fetched):
            question = str(raw.get("question") or "").strip()
            answer = str(raw.get("answer") or "").strip()
            match = _GSM8K_FINAL_RE.search(answer)
            if not question or not match:
                continue
            final_num = match.group(1).strip()
            steps = answer[: match.start()].strip()
            if not steps or scan_text_for_secrets_and_pii(question + "\n" + answer):
                continue
            rows.append(
                {
                    "id": f"gsm8k-{offset - batch_size + idx}",
                    "source": "openai/gsm8k:main@train",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"{question}\nShow your reasoning briefly and end with `Answer: <NUMBER>`.",
                        },
                        {
                            "role": "assistant",
                            "reasoning_content": steps,
                            "content": f"Answer: {final_num}",
                        },
                    ],
                }
            )
            if len(rows) >= target:
                break
    return rows


def main(argv: list[str] | None = None) -> int:
    """Download, filter, audit, and write the general-capability preservation JSONL."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Prepare open-licensed general-capability preservation JSONL.")
    parser.add_argument("--ultrachat_count", type=int, default=350, help="Number of UltraChat rows.")
    parser.add_argument("--gsm8k_count", type=int, default=150, help="Number of GSM8K math reasoning rows.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument("--output", required=True, help="Output JSONL path outside the git repository.")
    args = parser.parse_args(argv)

    rows = _build_ultrachat_rows(args.ultrachat_count, args.seed) + _build_gsm8k_rows(args.gsm8k_count, args.seed)
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    audit = audit_dataset(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    summary = {
        "output": str(out_path),
        "total_rows": len(rows),
        "ultrachat_rows": sum(1 for r in rows if r["source"].startswith("HuggingFaceH4/ultrachat")),
        "gsm8k_rows": sum(1 for r in rows if r["source"].startswith("openai/gsm8k")),
        "audit": audit,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0 if audit["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
