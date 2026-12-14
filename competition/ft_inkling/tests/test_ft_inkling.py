"""Unit tests for the ft-inkling Sigma detection benchmark, scorer, general eval, and CLI."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from competition.ft_inkling import run_train
from competition.ft_inkling.build_dataset import main as build_dataset_main
from competition.ft_inkling.check_contamination import audit_dataset, scan_text_for_secrets_and_pii
from competition.ft_inkling.eval_model import main as eval_main
from competition.ft_inkling.general_eval import (
    aggregate_general_scores,
    get_general_items,
    get_oracle_answer,
    score_general_item,
)
from competition.ft_inkling.generator import (
    EVAL_FAMILY_IDS,
    FRESH_FAMILY_IDS,
    TRAIN_FAMILY_IDS,
    generate_scenarios,
)
from competition.ft_inkling.schemas import SCHEMAS, extract_inkling_final_text, format_user_prompt
from competition.ft_inkling.scorer import aggregate_scores, extract_yaml, score_rule


def _sample_scenario() -> dict:
    return generate_scenarios("eval", seed=42, count=1, include_oracle=True)[0]


def test_family_splits_are_strictly_disjoint() -> None:
    assert len(TRAIN_FAMILY_IDS) >= 36
    assert len(EVAL_FAMILY_IDS) >= 25
    assert len(FRESH_FAMILY_IDS) >= 20
    assert not (TRAIN_FAMILY_IDS & EVAL_FAMILY_IDS)
    assert not (TRAIN_FAMILY_IDS & FRESH_FAMILY_IDS)
    assert not (EVAL_FAMILY_IDS & FRESH_FAMILY_IDS)


def test_generator_determinism_and_no_oracle_by_default() -> None:
    a = generate_scenarios("eval", seed=42, count=12, include_oracle=False)
    b = generate_scenarios("eval", seed=42, count=12, include_oracle=False)
    assert a == b
    assert all("oracle_yaml" not in sc for sc in a)

    fresh_a = generate_scenarios("fresh", seed=101, count=12, include_oracle=False)
    fresh_b = generate_scenarios("fresh", seed=202, count=12, include_oracle=False)
    assert fresh_a != fresh_b


@pytest.mark.parametrize("split,seed,count", [("train", 42, 80), ("eval", 42, 100), ("fresh", 777, 60)])
def test_all_oracle_rules_strict_pass(split: str, seed: int, count: int) -> None:
    scenarios = generate_scenarios(split, seed=seed, count=count, include_oracle=True)
    fence = "`" * 3
    results = []
    for sc in scenarios:
        prompt = format_user_prompt(sc)
        schema = SCHEMAS[sc["schema"]]
        for field_name in schema.field_names:
            assert field_name in prompt
        res = score_rule(f"{fence}yaml\n{sc['oracle_yaml']}\n{fence}", sc)
        assert res.strict_pass, (
            f"{sc['scenario_id']} ({sc['family_id']}): {res.error} tp={res.tp} fp={res.fp} fn={res.fn}"
        )
        results.append(res)
    agg = aggregate_scores(results)
    assert agg["strict_pass_rate"] == 1.0
    assert agg["mean_f1"] == 1.0
    assert agg["mean_fpr"] == 0.0


def test_scorer_rejects_invalid_yaml_and_unknown_fields() -> None:
    sc = _sample_scenario()
    r_empty = score_rule("", sc)
    assert not r_empty.valid_yaml
    assert r_empty.f1 == 0.0

    r_bad_yaml = score_rule("```yaml\ntitle: [unclosed\n```", sc)
    assert not r_bad_yaml.valid_yaml

    r_dup_key = score_rule(
        "```yaml\ntitle: Dup Key\nlogsource:\n  product: windows\n  category: process_creation\n"
        "detection:\n  selection:\n    CommandLine|contains: 'foo'\n    CommandLine|contains: 'bar'\n"
        "  condition: selection\n```",
        sc,
    )
    assert r_dup_key.valid_yaml
    assert not r_dup_key.valid_sigma
    assert "Duplicate key" in (r_dup_key.error or "")

    r_unknown = score_rule(
        "```yaml\ntitle: Bad Field\nlogsource:\n  product: windows\n  category: process_creation\n"
        "detection:\n  selection:\n    HallucinatedField|contains: 'foo'\n  condition: selection\n```",
        sc,
    )
    assert r_unknown.valid_yaml
    assert not r_unknown.fields_valid
    assert r_unknown.unknown_fields == ["HallucinatedField"]
    assert not r_unknown.strict_pass


def test_scorer_rejects_fieldless_keywords_and_logsource_mismatch() -> None:
    sc = _sample_scenario()
    r_kw = score_rule(
        "```yaml\ntitle: Bare Keyword\nlogsource:\n  product: windows\n  category: process_creation\n"
        "detection:\n  keywords:\n    - 'mimikatz'\n  condition: keywords\n```",
        sc,
    )
    assert not r_kw.fields_valid
    assert not r_kw.strict_pass

    wrong_ls = (
        sc["oracle_yaml"].replace("product: windows", "product: macos").replace("product: linux", "product: macos")
    )
    r_ls = score_rule(wrong_ls, sc)
    assert not r_ls.logsource_match
    assert not r_ls.strict_pass


def test_scorer_supports_regex_via_re2_and_blocks_sql_injection() -> None:
    wpc_sc = next(
        s for s in generate_scenarios("eval", seed=42, count=28) if s["schema"] == "windows_process_creation"
    )
    r_re = score_rule(
        "```yaml\ntitle: Regex Check\nlogsource:\n  product: windows\n  category: process_creation\n"
        "detection:\n  selection:\n    CommandLine|re: '.*'\n  condition: selection\n```",
        wpc_sc,
    )
    assert r_re.valid_sigma
    assert r_re.executed_ok
    assert r_re.tp > 0
    assert r_re.fp > 0  # Overly broad regex flags benign events too.
    assert not r_re.strict_pass

    # SQL-looking value inside a Sigma string is safely quoted and cannot modify SQLite.
    r_sqli = score_rule(
        "```yaml\ntitle: Injection Attempt\nlogsource:\n  product: windows\n  category: process_creation\n"
        'detection:\n  selection:\n    CommandLine|contains: "\'; DROP TABLE logs; --"\n  condition: selection\n```',
        wpc_sc,
    )
    assert r_sqli.valid_sigma
    assert r_sqli.executed_ok
    assert r_sqli.tp == 0
    assert r_sqli.fp == 0


def test_extract_inkling_final_text_separates_thinking() -> None:
    raw = (
        "<|content_thinking|>Let me think.<|end_message|>"
        "<|content_text|>FINAL_ANSWER<|end_message|><|content_model_end_sampling|>"
    )
    text, trunc = extract_inkling_final_text(raw)
    assert text == "FINAL_ANSWER"
    assert not trunc

    trunc_raw = "Still thinking without closing..."
    text2, trunc2 = extract_inkling_final_text(trunc_raw, prompt_opened_thinking=True)
    assert text2 == ""
    assert trunc2

    plain_raw = "Direct output<|end_message|>"
    text3, trunc3 = extract_inkling_final_text(plain_raw, prompt_opened_thinking=False)
    assert text3 == "Direct output"
    assert not trunc3


def test_extract_yaml_prefers_last_sigma_fence() -> None:
    text = (
        "Here is an example:\n```yaml\nfoo: bar\n```\n"
        "Final rule:\n```yaml\ntitle: Real\nlogsource:\n  product: windows\n"
        "detection:\n  sel:\n    Image: 'a'\n  condition: sel\n```"
    )
    extracted = extract_yaml(text)
    assert extracted is not None
    assert "title: Real" in extracted


def test_general_eval_oracle_and_wrong_answers() -> None:
    items = get_general_items(seed=42)
    assert len(items) == 60
    ok_res = [score_general_item(get_oracle_answer(it["item_id"]), it) for it in items]
    ok_agg = aggregate_general_scores(ok_res)
    assert ok_agg["overall_accuracy"] == 1.0
    for cat in ("instruction_following", "general_knowledge", "math", "tool_use"):
        assert ok_agg[cat] == 1.0

    bad_res = [score_general_item("not an answer", it) for it in items]
    assert aggregate_general_scores(bad_res)["overall_accuracy"] == 0.0


def test_eval_cli_oracle_and_responses_roundtrip(tmp_path: Path) -> None:
    out_dir = tmp_path / "oracle_run"
    rc = eval_main(
        [
            "--model",
            "oracle-test",
            "--backend",
            "oracle",
            "--split",
            "all",
            "--seeds",
            "42,43",
            "--count",
            "8",
            "--output_dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["splits"]["eval"]["across_seeds"]["mean_f1"]["mean"] == 1.0
    assert summary["splits"]["fresh"]["across_seeds"]["strict_pass_rate"]["mean"] == 1.0
    assert summary["splits"]["general"]["across_seeds"]["overall_accuracy"]["mean"] == 1.0

    # Rescore saved eval predictions via --backend responses.
    rescore_dir = tmp_path / "rescore_run"
    rc2 = eval_main(
        [
            "--model",
            "rescore-test",
            "--backend",
            "responses",
            "--responses_file",
            str(out_dir / "eval_seed42.jsonl"),
            "--split",
            "eval",
            "--seeds",
            "42",
            "--count",
            "8",
            "--output_dir",
            str(rescore_dir),
        ]
    )
    assert rc2 == 0
    rescore_summary = json.loads((rescore_dir / "summary.json").read_text(encoding="utf-8"))
    assert rescore_summary["splits"]["eval"]["across_seeds"]["strict_pass_rate"]["mean"] == 1.0


@pytest.mark.parametrize("model", ["thinkingmachines/Inkling-2-Mini", "example/adapter"])
def test_eval_uses_training_revision_only_for_the_base(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    module = Mock()
    runner = module.HaloModelRunner.return_value
    runner.generate_batch.return_value = ([""], {})
    monkeypatch.setitem(sys.modules, "competition.ft_inkling.halo_runner", module)
    eval_main(["--model", model, "--split", "eval", "--count", "1"])
    revision = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9" if model == "thinkingmachines/Inkling-2-Mini" else None
    module.HaloModelRunner.assert_called_once_with(model, revision=revision)
    assert [call.kwargs["seed"] for call in runner.generate_batch.call_args_list] == [42, 43, 44]


def test_training_pointer_checks_source_and_restores_exact_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    prompt = "Read SAMPLE once."
    row = {"id": "ultrachat-think-5293", "messages": [{"content": prompt}, {"content": "SAMPLE"}]}
    line = (json.dumps(row) + "\n").encode()
    original = b"{}\n" * 118 + line + b"{}\n"
    masked = original.replace(b"SAMPLE", b"[ULTRACHAT_SOURCE_SPAN]")
    parts = {"_MASKED_SHA": masked, "_PROMPT_SHA": prompt.encode(), "_ROW_SHA": line, "_TRAIN_SHA": original}
    for name, data in parts.items():
        monkeypatch.setattr(run_train, name, hashlib.sha256(data).hexdigest())
    source = Mock(return_value=prompt)
    monkeypatch.setattr(run_train, "_load_source_prompt", source)
    with pytest.raises(ValueError, match="masked train.jsonl"):
        run_train.restore_training_file(masked + b"\n")
    source.assert_not_called()
    assert run_train.restore_training_file(masked) == original
    source.return_value = "Read OTHER once."
    with pytest.raises(ValueError, match="UltraChat prompt"):
        run_train.restore_training_file(masked)
    source.return_value = prompt
    monkeypatch.setattr(run_train, "_TRAIN_SHA", "invalid")
    with pytest.raises(ValueError, match="training input"):
        run_train.restore_training_file(masked)


def test_training_wrapper_uses_only_verified_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    masked = tmp_path / "train.jsonl"
    masked.write_bytes(b"masked")
    restore = Mock(return_value=b"verified")
    monkeypatch.setattr(run_train, "restore_training_file", restore)
    launches = []

    def check_launch(command, *, check, env):
        assert check and command[:2] == [sys.executable, "scripts/training/sft.py"]
        config = Path(command[2])
        recipe = yaml.safe_load(config.read_text())
        assert recipe["test_size"] == 0.05 and recipe["seed"] == 42 and recipe["num_train_epochs"] == 2
        (train,) = recipe["dataset"]
        assert Path(train).read_bytes() == b"verified"
        assert Path(train).parent == Path(env["HF_DATASETS_CACHE"]).parent == config.parent
        launches.append(config)

    monkeypatch.setattr(subprocess, "run", check_launch)
    argv = ["run_train.py", "--train-file", str(masked)]
    monkeypatch.setattr(sys, "argv", [*argv, "--check-only"])
    run_train.main()
    restore.assert_called_once_with(b"masked")
    assert not launches
    monkeypatch.setattr(sys, "argv", argv)
    run_train.main()
    assert len(launches) == 1 and not launches[0].parent.exists()
    assert masked.read_bytes() == b"masked"


def test_run_eval_shell_wrapper(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    script = repo_root / "competition" / "ft_inkling" / "run_eval.sh"
    out_dir = tmp_path / "shell_run"
    proc = subprocess.run(
        [
            "bash",
            str(script),
            "--backend",
            "oracle",
            "--split",
            "eval",
            "--seeds",
            "42",
            "--count",
            "4",
            "--output_dir",
            str(out_dir),
        ],
        env={"PATH": "/usr/bin:/bin", "PYTHON_BIN": sys.executable},
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert parsed["splits"]["eval"]["across_seeds"]["mean_f1"]["mean"] == 1.0
    assert parsed["sampling"] == {"batch_size": 16, "max_new_tokens": 2048, "temperature": 0.2, "top_p": 0.95}


def test_contamination_audit_and_secret_scanner() -> None:
    assert scan_text_for_secrets_and_pii("safe text alice@example.com 192.0.2.10") == []
    non_public_email = "person" + "@" + "realcompany.com"
    assert "non_placeholder_email" in scan_text_for_secrets_and_pii(f"contact {non_public_email}")
    fake_aws = "AK" + "IA" + "0" * 16
    assert "aws_key" in scan_text_for_secrets_and_pii(f"key {fake_aws}")

    ev_sc = generate_scenarios("eval", seed=42, count=100, include_oracle=True)[0]
    leaked_row = {
        "id": "leak-1",
        "messages": [
            {"role": "user", "content": format_user_prompt(ev_sc)},
            {"role": "assistant", "content": ev_sc["oracle_yaml"]},
        ],
    }
    report = audit_dataset([leaked_row])
    assert not report["clean"]
    assert report["exact_contamination_count"] == 1


def test_build_dataset_oracle_pipeline(tmp_path: Path) -> None:
    out_dir = tmp_path / "ds_build"
    rc = build_dataset_main(
        [
            "--provider",
            "oracle",
            "--model",
            "oracle",
            "--count",
            "20",
            "--seed",
            "42",
            "--output_dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["verified_sigma"] == 20
    assert manifest["audit"]["clean"] is True
    assert (out_dir / "train.jsonl").is_file()
    assert (out_dir / "val.jsonl").is_file()


def test_author_and_repair_split_invariants() -> None:
    eval_scs = generate_scenarios("eval", seed=42, count=100, include_oracle=True)
    authors = [sc for sc in eval_scs if sc["task_type"] == "author"]
    repairs = [sc for sc in eval_scs if sc["task_type"] == "repair"]
    assert len(authors) == 50
    assert len(repairs) == 50

    for sc in eval_scs:
        triage = sc["triage_samples"]
        assert len(triage["attack_examples"]) >= 1
        assert len(triage["benign_examples"]) >= 1
        schema_fields = SCHEMAS[sc["schema"]].field_names
        # Check scored events have >= 4 positives and >= 6 hard negatives after triage split.
        assert sum(1 for e in sc["events"] if e["label"] == 1) >= 4
        assert sum(1 for e in sc["events"] if e["label"] == 0) >= 10
        prompt = format_user_prompt(sc)
        assert "Sample triage telemetry" in prompt
        for field_name in schema_fields:
            assert field_name in prompt
        if sc["task_type"] == "repair":
            assert "Current Sigma rule to fix:" in prompt
            broken_res = score_rule(sc["broken_yaml"], sc)
            assert not broken_res.strict_pass, f"Broken rule passed on {sc['scenario_id']} ({sc['flaw_kind']})"
            oracle_res = score_rule(sc["oracle_yaml"], sc)
            assert oracle_res.strict_pass, f"Oracle failed on {sc['scenario_id']}: {oracle_res.error}"
