"""Prepare a 100%-thinking-aligned general-capability preservation JSONL mix for Inkling-2-Mini SFT."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from competition.ft_inkling.check_contamination import audit_dataset, scan_text_for_secrets_and_pii
from competition.ft_inkling.synthesize_scenarios import PROVIDER_ENDPOINTS, extract_message_content, load_api_key

logger = logging.getLogger(__name__)

_GSM8K_FINAL_RE = re.compile(r"####\s*([^\n]+)")
_GSM8K_CALC_RE = re.compile(r"<<[^<>]+>>")
_MC_ANS_RE = re.compile(r"Answer:\s*([A-E])\b", re.IGNORECASE)
_HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict[str, Any]]:
    """Fetch rows from the Hugging Face Datasets Server JSON API without extra dependencies."""
    url = f"{_HF_ROWS_URL}?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    req = urllib.request.Request(url, headers={"User-Agent": "ft-inkling-dataset-builder/1.0"})
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return [entry["row"] for entry in body.get("rows", [])]


def _call_thinking_teacher(
    *,
    url: str,
    api_key: str,
    model: str,
    user_prompt: str,
    system_prompt: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    reasoning_effort: str = "low",
    max_retries: int = 4,
) -> tuple[str, str]:
    """Call a reasoning-capable teacher API and return (reasoning_content, content)."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "ft-inkling-general-mix/1.0",
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            msg = (body.get("choices") or [{}])[0].get("message") or {}
            content = extract_message_content(msg.get("content")).strip()
            rc = str(msg.get("reasoning_content") or "").strip()
            if not content or not rc:
                raise ValueError("Missing content or reasoning_content in teacher reply.")
            return rc, content
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            if attempt + 1 >= max_retries:
                break
            time.sleep(min(15.0, (1.8**attempt) + random.uniform(0.1, 0.5)))
    raise RuntimeError(f"Thinking teacher failed after {max_retries} attempts: {last_err}")


def _build_ultrachat_thinking_rows(
    target: int,
    seed: int,
    *,
    url: str,
    api_key: str,
    model: str,
    concurrency: int,
) -> list[dict[str, Any]]:
    """Sample single-turn UltraChat prompts and generate concise reasoning_content + content."""
    rng = random.Random(seed)
    prompts: list[tuple[str, str]] = []
    offset = rng.randint(0, 8000)
    attempts = 0
    while len(prompts) < int(target * 1.2) and attempts < 25:
        attempts += 1
        fetched = _fetch_hf_rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", offset, 100)
        offset += 100
        if not fetched:
            break
        for idx, raw in enumerate(fetched):
            msgs = raw.get("messages") or []
            if not msgs or msgs[0].get("role") != "user":
                continue
            user_text = str(msgs[0].get("content") or "").strip()
            if not (25 <= len(user_text) <= 900):
                continue
            if scan_text_for_secrets_and_pii(user_text):
                continue
            prompts.append((f"ultrachat-think-{offset - 100 + idx}", user_text))
            if len(prompts) >= int(target * 1.2):
                break

    rows: list[dict[str, Any]] = []

    def _solve(item: tuple[str, str]) -> dict[str, Any] | None:
        rid, uprompt = item
        try:
            rc, ans = _call_thinking_teacher(
                url=url,
                api_key=api_key,
                model=model,
                user_prompt=uprompt,
                max_tokens=1024,
                temperature=0.3,
                reasoning_effort="low",
            )
        except Exception:
            return None
        if len(rc) > 2000 or len(ans) > 2500 or scan_text_for_secrets_and_pii(rc + "\n" + ans):
            return None
        return {
            "id": rid,
            "source": f"HuggingFaceH4/ultrachat_200k+thinking:{model}",
            "messages": [
                {"role": "user", "content": uprompt},
                {"role": "assistant", "reasoning_content": rc, "content": ans},
            ],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        for res in pool.map(_solve, prompts):
            if res is not None:
                rows.append(res)
                if len(rows) >= target:
                    break
    logger.info("UltraChat thinking rows built: %d/%d", len(rows), target)
    return rows


def _build_arc_thinking_rows(
    target: int,
    seed: int,
    *,
    url: str,
    api_key: str,
    model: str,
    concurrency: int,
) -> list[dict[str, Any]]:
    """Build verified general-knowledge MC rows from allenai/ai2_arc with reasoning_content."""
    rng = random.Random(seed + 31)
    raw_items: list[tuple[str, str, str]] = []
    for cfg in ("ARC-Challenge", "ARC-Easy"):
        offset = rng.randint(0, 400)
        for _ in range(5):
            fetched = _fetch_hf_rows("allenai/ai2_arc", cfg, "train", offset, 100)
            offset += 100
            if not fetched:
                break
            for idx, raw in enumerate(fetched):
                q = str(raw.get("question") or "").strip()
                choices = raw.get("choices") or {}
                labels = choices.get("label") or []
                texts = choices.get("text") or []
                ans_key = str(raw.get("answerKey") or "").strip().upper()
                if not q or len(labels) != len(texts) or ans_key not in ("A", "B", "C", "D"):
                    continue
                if any(str(lbl).upper() not in ("A", "B", "C", "D") for lbl in labels):
                    continue
                opt_lines = "\n".join(f"{lbl}) {txt}" for lbl, txt in zip(labels, texts, strict=True))
                prompt = f"{q}\n\n{opt_lines}\n\nAnswer concisely and end your response with `Answer: <LETTER>`."
                if scan_text_for_secrets_and_pii(prompt):
                    continue
                raw_items.append((f"arc-{cfg.lower()}-{offset - 100 + idx}", prompt, ans_key))

    rng.shuffle(raw_items)
    selected = raw_items[: int(target * 1.25)]
    rows: list[dict[str, Any]] = []

    def _solve(item: tuple[str, str, str]) -> dict[str, Any] | None:
        rid, prompt, expected_letter = item
        try:
            rc, ans = _call_thinking_teacher(
                url=url,
                api_key=api_key,
                model=model,
                user_prompt=prompt,
                max_tokens=512,
                temperature=0.1,
                reasoning_effort="low",
            )
        except Exception:
            return None
        matches = _MC_ANS_RE.findall(ans)
        if not matches or matches[-1].upper() != expected_letter:
            return None
        if scan_text_for_secrets_and_pii(rc + "\n" + ans):
            return None
        return {
            "id": rid,
            "source": f"allenai/ai2_arc+thinking:{model}",
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "reasoning_content": rc, "content": ans},
            ],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        for res in pool.map(_solve, selected):
            if res is not None:
                rows.append(res)
                if len(rows) >= target:
                    break
    logger.info("ARC thinking rows built: %d/%d", len(rows), target)
    return rows


def _build_gsm8k_rows(target: int, seed: int) -> list[dict[str, Any]]:
    """Fetch math reasoning rows from openai/gsm8k (MIT) with clean natural reasoning_content."""
    rng = random.Random(seed + 17)
    rows: list[dict[str, Any]] = []
    offset = rng.randint(0, 2000)
    attempts = 0
    while len(rows) < target and attempts < 18:
        attempts += 1
        fetched = _fetch_hf_rows("openai/gsm8k", "main", "train", offset, 100)
        offset += 100
        if not fetched:
            break
        for idx, raw in enumerate(fetched):
            question = str(raw.get("question") or "").strip()
            answer = str(raw.get("answer") or "").strip()
            match = _GSM8K_FINAL_RE.search(answer)
            if not question or not match:
                continue
            final_num = match.group(1).strip()
            steps = _GSM8K_CALC_RE.sub("", answer[: match.start()]).strip()
            if not steps or scan_text_for_secrets_and_pii(question + "\n" + steps):
                continue
            rows.append(
                {
                    "id": f"gsm8k-{offset - 100 + idx}",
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
    logger.info("GSM8K thinking rows built: %d/%d", len(rows), target)
    return rows


def _check_exact_json_keys(text: str, expected_keys: set[str]) -> bool:
    """Return True iff text is raw JSON representing an object with exactly expected_keys."""
    stripped = text.strip()
    if stripped.startswith("```"):
        return False
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return isinstance(obj, dict) and set(obj.keys()) == expected_keys


def _build_verified_if_thinking_rows(
    target: int,
    seed: int,
    *,
    url: str,
    api_key: str,
    model: str,
    concurrency: int,
) -> list[dict[str, Any]]:
    """Generate and verify constraint-following instruction rows with native thinking traces."""
    rng = random.Random(seed + 53)
    topics = (
        "photosynthesis",
        "tectonic plates",
        "ocean tides",
        "compilers",
        "public key encryption",
        "supply chain logistics",
        "urban transit",
        "solar panels",
        "glaciers",
        "rainforests",
        "satellites",
        "batteries",
        "bridges",
        "microscopes",
        "wind turbines",
        "railroads",
        "coral reefs",
        "volcanoes",
        "electric motors",
        "fiber optics",
        "memory caching",
        "load balancing",
        "file compression",
        "water desalination",
        "hydroponics",
        "geothermal energy",
        "antibiotics",
        "vaccination",
        "fermentation",
        "glassblowing",
        "cartography",
        "seismology",
        "meteorology",
        "acoustics",
        "aerodynamics",
        "metallurgy",
        "optics",
        "robotics",
        "thermodynamics",
        "electromagnetism",
        "bioluminescence",
        "migration",
        "pollination",
        "erosion",
        "recycling",
        "composting",
        "aquifers",
        "estuaries",
        "canyons",
        "deserts",
        "tundra",
        "wetlands",
        "mangroves",
        "savannas",
        "steppes",
        "fjords",
        "atolls",
        "deltas",
        "caverns",
        "geysers",
    )

    specs: list[tuple[str, str, Any]] = []
    idx = 0
    for topic in topics:
        lo = rng.choice((15, 20, 25, 30))
        hi = lo + rng.choice((8, 10, 12))
        specs.append(
            (
                f"if-wc-{idx:04d}",
                f"Write a single paragraph explaining {topic} using between {lo} and {hi} words inclusive. Output only the paragraph.",
                lambda text, lo=lo, hi=hi: "\n" not in text.strip() and lo <= len(text.split()) <= hi,
            )
        )
        idx += 1
        nb = rng.choice((3, 4, 5))
        specs.append(
            (
                f"if-bul-{idx:04d}",
                f"List exactly {nb} facts about {topic} as Markdown bullets starting with `- `. Output only the bullets.",
                lambda text, nb=nb: len([ln for ln in text.strip().splitlines() if ln.strip()]) == nb
                and all(ln.lstrip().startswith("- ") for ln in text.strip().splitlines() if ln.strip()),
            )
        )
        idx += 1
        forb = rng.choice(("e", "a", "o"))
        specs.append(
            (
                f"if-forb-{idx:04d}",
                f"Write one short sentence (at least 6 words) about {topic} without using the letter '{forb}' (uppercase or lowercase). Output only the sentence.",
                lambda text, forb=forb: len(text.split()) >= 6
                and forb not in text.lower()
                and "\n" not in text.strip(),
            )
        )
        idx += 1
        specs.append(
            (
                f"if-json-{idx:04d}",
                f'Respond with a raw JSON object (no markdown fence, no extra text) about {topic} with exact keys "topic", "summary", and "example".',
                lambda text: _check_exact_json_keys(text, {"topic", "summary", "example"}),
            )
        )
        idx += 1
        specs.append(
            (
                f"if-upper-{idx:04d}",
                f"Write a single all-uppercase sentence of 8 to 14 words describing {topic}. Output only that sentence.",
                lambda text: (
                    "\n" not in text.strip()
                    and 8 <= len(text.split()) <= 14
                    and text == text.upper()
                    and any(ch.isalpha() for ch in text)
                ),
            )
        )
        idx += 1

    rng.shuffle(specs)
    chosen = specs[: int(target * 1.3)]
    rows: list[dict[str, Any]] = []

    def _solve(spec: tuple[str, str, Any]) -> dict[str, Any] | None:
        rid, prompt, check_fn = spec
        try:
            rc, ans = _call_thinking_teacher(
                url=url,
                api_key=api_key,
                model=model,
                user_prompt=prompt,
                max_tokens=768,
                temperature=0.3,
                reasoning_effort="low",
            )
        except Exception:
            return None
        try:
            ok = bool(check_fn(ans))
        except Exception:
            return None
        if not ok or scan_text_for_secrets_and_pii(rc + "\n" + ans):
            return None
        return {
            "id": rid,
            "source": f"synthetic:if_verified+thinking:{model}",
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "reasoning_content": rc, "content": ans},
            ],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        for res in pool.map(_solve, chosen):
            if res is not None:
                rows.append(res)
                if len(rows) >= target:
                    break
    logger.info("Verified IF thinking rows built: %d/%d", len(rows), target)
    return rows


def _build_tool_thinking_rows(target: int, seed: int) -> list[dict[str, Any]]:
    """Generate deterministic JSON tool-calling rows with concise native reasoning_content."""
    rng = random.Random(seed + 99)
    tool_catalog = [
        (
            "query_inventory",
            "Look up stock count for a warehouse SKU.",
            ("sku", "warehouse"),
            lambda r: {
                "sku": f"SKU-{r.randint(1000, 9999)}",
                "warehouse": r.choice(("us-east", "eu-west", "ap-south")),
            },
            lambda a: f"Check remaining stock for {a['sku']} in the {a['warehouse']} warehouse.",
        ),
        (
            "schedule_backup",
            "Create a scheduled snapshot job for a database cluster.",
            ("cluster_id", "retention_days", "encrypt"),
            lambda r: {
                "cluster_id": f"db-{r.choice(('alpha', 'beta', 'gamma'))}-{r.randint(1, 9)}",
                "retention_days": r.choice((7, 14, 30, 60)),
                "encrypt": r.choice((True, False)),
            },
            lambda a: (
                f"Schedule a backup for cluster {a['cluster_id']} with {a['retention_days']}-day retention "
                f"and encryption set to {'enabled' if a['encrypt'] else 'disabled'}."
            ),
        ),
        (
            "list_deployments",
            "List active service deployments in a namespace.",
            ("namespace", "limit"),
            lambda r: {
                "namespace": r.choice(("payments", "search", "catalog", "analytics")),
                "limit": r.choice((5, 10, 25, 50)),
            },
            lambda a: f"Show up to {a['limit']} active deployments in the {a['namespace']} namespace.",
        ),
        (
            "create_calendar_hold",
            "Reserve a meeting room for a team sync.",
            ("room", "duration_minutes", "remote_link"),
            lambda r: {
                "room": r.choice(("Maple", "Cedar", "Birch", "Spruce")),
                "duration_minutes": r.choice((15, 30, 45, 60)),
                "remote_link": r.choice((True, False)),
            },
            lambda a: (
                f"Book the {a['room']} room for {a['duration_minutes']} minutes "
                f"({'with' if a['remote_link'] else 'without'} a remote video link)."
            ),
        ),
        (
            "fetch_weather_forecast",
            "Retrieve multi-day weather outlook for a city.",
            ("city", "days", "units"),
            lambda r: {
                "city": r.choice(("Halifax", "Ottawa", "Lyon", "Osaka", "Zurich")),
                "days": r.randint(1, 7),
                "units": r.choice(("metric", "imperial")),
            },
            lambda a: f"Get a {a['days']}-day weather forecast for {a['city']} using {a['units']} units.",
        ),
        (
            "export_metrics_csv",
            "Export time-series metrics for a service over a lookback window.",
            ("service", "hours", "aggregation"),
            lambda r: {
                "service": r.choice(("gateway", "indexer", "worker-pool", "billing-api")),
                "hours": r.choice((1, 6, 12, 24, 72)),
                "aggregation": r.choice(("avg", "p95", "p99", "max")),
            },
            lambda a: f"Export {a['aggregation']} metrics for {a['service']} over the last {a['hours']} hours.",
        ),
    ]

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    attempts = 0
    while len(rows) < target and attempts < target * 5:
        attempts += 1
        chosen_idx = rng.randrange(len(tool_catalog))
        distractor_idxs = [i for i in range(len(tool_catalog)) if i != chosen_idx]
        shown_idxs = [chosen_idx, *rng.sample(distractor_idxs, 2)]
        rng.shuffle(shown_idxs)

        name, _, params, arg_gen, req_fn = tool_catalog[chosen_idx]
        args_obj = arg_gen(rng)
        tool_lines = [
            f"- {tool_catalog[i][0]}({', '.join(tool_catalog[i][2])}): {tool_catalog[i][1]}" for i in shown_idxs
        ]
        user_prompt = (
            "Available tools:\n"
            + "\n".join(tool_lines)
            + f"\n\nUser request: {req_fn(args_obj)}\n"
            + 'Respond with a single JSON object of the form {"name": "<tool_name>", "arguments": {<args>}} '
            + "and no other text."
        )
        if user_prompt in seen:
            continue
        seen.add(user_prompt)
        answer_json = json.dumps({"name": name, "arguments": args_obj}, ensure_ascii=False)
        rc = (
            f"The request maps to `{name}` with required parameters ({', '.join(params)}). "
            "Verify argument types and emit only the single JSON object."
        )
        rows.append(
            {
                "id": f"toolcall-think-{len(rows):04d}",
                "source": "synthetic:tool_calling_preservation_thinking",
                "messages": [
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "reasoning_content": rc, "content": answer_json},
                ],
            }
        )
    logger.info("Tool-calling thinking rows built: %d/%d", len(rows), target)
    return rows


def main(argv: list[str] | None = None) -> int:
    """Build, audit, and save the 100%-thinking-aligned general preservation JSONL."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Prepare 100%-thinking-aligned general preservation JSONL.")
    parser.add_argument("--provider", choices=("nebius", "baseten"), default="nebius", help="Thinking teacher API.")
    parser.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro", help="Thinking teacher model ID.")
    parser.add_argument("--env_file", default=None, help="Optional .env file with API keys.")
    parser.add_argument("--concurrency", type=int, default=16, help="Concurrent API workers.")
    parser.add_argument("--ultrachat_count", type=int, default=600, help="Thinking UltraChat rows.")
    parser.add_argument("--arc_count", type=int, default=500, help="Verified ARC general-knowledge thinking rows.")
    parser.add_argument("--gsm8k_count", type=int, default=450, help="GSM8K math thinking rows.")
    parser.add_argument("--if_count", type=int, default=250, help="Verified instruction-following thinking rows.")
    parser.add_argument("--tool_count", type=int, default=200, help="Structured tool-calling thinking rows.")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument("--output", required=True, help="Output JSONL path outside the git repository.")
    args = parser.parse_args(argv)

    url, _ = PROVIDER_ENDPOINTS[args.provider]
    api_key = load_api_key(args.provider, args.env_file)

    rows = (
        _build_ultrachat_thinking_rows(
            args.ultrachat_count, args.seed, url=url, api_key=api_key, model=args.model, concurrency=args.concurrency
        )
        + _build_arc_thinking_rows(
            args.arc_count, args.seed, url=url, api_key=api_key, model=args.model, concurrency=args.concurrency
        )
        + _build_gsm8k_rows(args.gsm8k_count, args.seed)
        + _build_verified_if_thinking_rows(
            args.if_count, args.seed, url=url, api_key=api_key, model=args.model, concurrency=args.concurrency
        )
        + _build_tool_thinking_rows(args.tool_count, args.seed)
    )
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    valid_rows = [
        r
        for r in rows
        if r["messages"][-1].get("reasoning_content", "").strip() and r["messages"][-1].get("content", "").strip()
    ]

    audit = audit_dataset(valid_rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        for row in valid_rows:
            handle.write(json.dumps(row) + "\n")

    by_source: dict[str, int] = {}
    for r in valid_rows:
        src = str(r["source"])
        by_source[src] = by_source.get(src, 0) + 1

    summary = {
        "output": str(out_path),
        "total_rows": len(valid_rows),
        "all_have_reasoning_content": len(valid_rows) == len(rows),
        "by_source": by_source,
        "audit": audit,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0 if audit["clean"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
