#!/usr/bin/env python
import functools
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from transformers.tokenization_utils_base import TruncationStrategy

from halo.data.conversation import resolve_json_value
from halo.data.pipeline import map_cache_key, text_rows, vlm_rows
from halo.data.pipeline.map_cache_key import function_cache_id, kwargs_fingerprint, map_cache_file_name
from halo.data.pipeline.preferences import (
    prepare_generative_dataset,
    prepare_preference_datasets,
    render_preference_row,
)
from halo.data.pipeline.text_rows import (
    build_chat_row_processor,
    build_text_batch_processor,
    prepare_generative_row,
    render_row_conversation,
    text_render_kwargs,
    text_row_costs,
)
from halo.data.pipeline.vlm_rows import build_vlm_row_processor
from tests.common.effort_templates import LEVEL_LINES, QWEN3_6_EFFORT_TEMPLATE
from tests.common.tiny_models import word_level_tokenizer


def _helper_func_a(x):
    return x + 1


def _helper_func_b(x):
    return x * 2


def test_function_id_deterministic():
    id1 = function_cache_id(_helper_func_a)
    id2 = function_cache_id(_helper_func_a)
    assert id1 == id2, f"Expected same ID, got '{id1}' and '{id2}'"


def test_function_id_different_functions():
    id_a = function_cache_id(_helper_func_a)
    id_b = function_cache_id(_helper_func_b)
    assert id_a != id_b, f"Expected different IDs, both got '{id_a}'"


def test_function_id_contains_name():
    fid = function_cache_id(_helper_func_a)
    assert "_helper_func_a" in fid, f"Expected '_helper_func_a' in '{fid}'"


def test_function_id_with_lambda():
    fid = function_cache_id(lambda x: x + 10)
    assert isinstance(fid, str)
    assert fid.startswith("<lambda>_"), f"Expected '<lambda>_...' prefix, got '{fid}'"
    assert len(fid) > len("<lambda>_")


def test_function_id_partial_distinguishes_bound_tokenizer():
    """A partial exposes no source, __code__ or __closure__, so an identifier reading only those collapses to
    ``functools.unknown`` and partials over different tokenizers share one cache file."""
    p_a = functools.partial(prepare_generative_row, tokenizer=_StubTokenizer("modelA", 201088), max_length=4096)
    p_b = functools.partial(prepare_generative_row, tokenizer=_StubTokenizer("modelB", 262155), max_length=4096)
    id_a = function_cache_id(p_a)
    id_b = function_cache_id(p_b)
    assert id_a != id_b, f"partials binding different tokenizers collided on '{id_a}'"
    assert "prepare_generative_row" in id_a, f"expected wrapped func name in '{id_a}'"


def test_function_id_partial_distinguishes_bound_scalar():
    tok = _StubTokenizer("modelA", 201088)
    p_short = functools.partial(prepare_generative_row, tokenizer=tok, max_length=4096)
    p_long = functools.partial(prepare_generative_row, tokenizer=tok, max_length=36000)
    assert function_cache_id(p_short) != function_cache_id(p_long)


def test_function_id_partial_deterministic():
    def mk():
        return functools.partial(prepare_generative_row, tokenizer=_StubTokenizer("modelA", 201088), max_length=4096)

    assert function_cache_id(mk()) == function_cache_id(mk())


def test_kwargs_fingerprint_empty():
    result = kwargs_fingerprint({})
    assert result == "", f"Expected '', got '{result}'"


def test_kwargs_fingerprint_distinguishes_name_or_path():
    """Otherwise one model's cached token IDs are reused for another (OOB embedding gather)."""

    class _Tok:
        def __init__(self, nop):
            self.name_or_path = nop

    fp_a = kwargs_fingerprint({"tokenizer": _Tok("Qwen/Qwen3-4B")})
    fp_b = kwargs_fingerprint({"tokenizer": _Tok("meta-llama/Llama-3-8B")})
    assert fp_a != fp_b, "Different tokenizers must produce different fingerprints"


def test_kwargs_fingerprint_distinguishes_vocab_size():
    class _Cfg:
        def __init__(self, vs):
            self.vocab_size = vs

    fp_a = kwargs_fingerprint({"config": _Cfg(32000)})
    fp_b = kwargs_fingerprint({"config": _Cfg(151936)})
    assert fp_a != fp_b


def test_kwargs_fingerprint_distinguishes_chat_template():
    """A --chat_template override mutates tokenizer.chat_template in place without changing name_or_path or
    vocab_size, so the identity key must fold the template in."""

    class _Tok:
        def __init__(self, template):
            self.name_or_path = "same/model"
            self.vocab_size = 1000
            self.chat_template = template

    fp_a = kwargs_fingerprint({"tokenizer": _Tok("{{ messages }}")})
    fp_b = kwargs_fingerprint({"tokenizer": _Tok("{{ messages }}<eot>")})
    fp_a2 = kwargs_fingerprint({"tokenizer": _Tok("{{ messages }}")})
    assert fp_a != fp_b, "Different chat_template must produce different fingerprints"
    assert fp_a == fp_a2, "Same chat_template must be stable"


def test_kwargs_fingerprint_distinguishes_primitive_values():
    assert kwargs_fingerprint({"max_length": 1024}) != kwargs_fingerprint({"max_length": 4096})


def test_kwargs_fingerprint_opaque_object_uses_type_name():
    """Two instances of one opaque type share a fingerprint, since only the type name is captured."""

    class _OpaqueA:
        pass

    class _OpaqueB:
        pass

    fp_a1 = kwargs_fingerprint({"obj": _OpaqueA()})
    fp_a2 = kwargs_fingerprint({"obj": _OpaqueA()})
    fp_b = kwargs_fingerprint({"obj": _OpaqueB()})
    assert fp_a1 == fp_a2, "Same opaque type → same fingerprint (only type name captured)"
    assert fp_a1 != fp_b, "Different opaque type → different fingerprint"


def test_kwargs_fingerprint_sorted_keys():
    fp1 = kwargs_fingerprint({"a": 1, "b": 2, "c": 3})
    fp2 = kwargs_fingerprint({"c": 3, "a": 1, "b": 2})
    assert fp1 == fp2, f"Different key orders should produce same fingerprint: '{fp1}' vs '{fp2}'"


def test_resolve_json_value_passthrough_list():
    value = [{"role": "user", "content": "hi"}]
    assert resolve_json_value(value) is value


def test_resolve_json_value_passes_through_invalid_string():
    """A mis-specified conversation_field then surfaces as a clear chat-template error, not a JSONDecodeError inside
    a map worker."""
    assert resolve_json_value("{not valid json") == "{not valid json"
    assert resolve_json_value("plain text") == "plain text"
    assert resolve_json_value("") == ""
    assert resolve_json_value('{"role": "user"}') == {"role": "user"}
    assert resolve_json_value("[1, 2]") == [1, 2]
    assert resolve_json_value([{"role": "user"}]) == [{"role": "user"}]


class _RecordingTokenizer:
    """Records apply_chat_template kwargs, so a test can assert ``tools`` is forwarded only when the row carries a
    value."""

    bos_token = None
    pad_token = "<pad>"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, tokenize=False, **kwargs):
        self.calls.append({"messages": messages, "tokenize": tokenize, **kwargs})
        tools = kwargs.get("tools")
        suffix = f"|tools={len(tools)}" if tools else "|no-tools"
        # A per-message suffix keeps the render prefix-consistent, the invariant the preference helper enforces.
        return "".join(m["content"] + suffix for m in messages)

    def __call__(self, text, **kwargs):
        ids = list(range(len(text.split())))
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def test_apply_chat_template_forwards_tools_when_present():
    tokenizer = _RecordingTokenizer()
    tools = [{"type": "function", "function": {"name": "calc"}}]
    row = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
    }
    render_row_conversation(row, tokenizer, conversation_field="messages", tools_field="tools")
    assert tokenizer.calls and tokenizer.calls[-1].get("tools") == tools


def test_apply_chat_template_omits_tools_when_field_missing():
    tokenizer = _RecordingTokenizer()
    row = {"messages": [{"role": "user", "content": "hi"}]}
    render_row_conversation(row, tokenizer, conversation_field="messages", tools_field="tools")
    assert tokenizer.calls and "tools" not in tokenizer.calls[-1]


def test_apply_chat_template_parses_json_tools():
    tokenizer = _RecordingTokenizer()
    tools = [{"type": "function", "function": {"name": "calc"}}]
    row = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": json.dumps(tools),
    }
    render_row_conversation(row, tokenizer, conversation_field="messages", tools_field="tools")
    assert tokenizer.calls[-1].get("tools") == tools


def test_apply_chat_template_parses_json_messages():
    tokenizer = _RecordingTokenizer()
    row = {
        "messages": json.dumps([{"role": "user", "content": "hi"}]),
    }
    render_row_conversation(row, tokenizer, conversation_field="messages")
    assert tokenizer.calls[-1]["messages"] == [{"role": "user", "content": "hi"}]


def test_build_chat_row_processor_threads_tools():
    tokenizer = _RecordingTokenizer()
    tools = [{"type": "function", "function": {"name": "calc"}}]
    processor = build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=128,
        conversation_field="messages",
        tools_field="tools",
        eos_token_ids=frozenset(),
    )
    row = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
    }
    processor(row)
    # First call is the length-check apply_chat_template.
    assert any(call.get("tools") == tools for call in tokenizer.calls)


def test_preference_helper_threads_tools():
    tokenizer = _RecordingTokenizer()
    tools = [{"type": "function", "function": {"name": "calc"}}]
    row = {
        "prompt": [{"role": "user", "content": "q"}],
        "chosen": [{"role": "assistant", "content": "a1"}],
        "rejected": [{"role": "assistant", "content": "a2"}],
        "tools": tools,
    }
    render_preference_row(row, tokenizer, tools_field="tools")
    tools_calls = [c for c in tokenizer.calls if c.get("tools") == tools]
    assert len(tools_calls) == 3, f"Expected 3 calls with tools, got {len(tools_calls)} of {len(tokenizer.calls)}"


def test_preference_helper_omits_tools_when_field_unset():
    tokenizer = _RecordingTokenizer()
    row = {
        "prompt": [{"role": "user", "content": "q"}],
        "chosen": [{"role": "assistant", "content": "a1"}],
        "rejected": [{"role": "assistant", "content": "a2"}],
    }
    render_preference_row(row, tokenizer)
    assert all("tools" not in c for c in tokenizer.calls)


def test_preference_helper_parses_json_tools():
    tokenizer = _RecordingTokenizer()
    tools = [{"type": "function", "function": {"name": "calc"}}]
    row = {
        "prompt": [{"role": "user", "content": "q"}],
        "chosen": [{"role": "assistant", "content": "a1"}],
        "rejected": [{"role": "assistant", "content": "a2"}],
        "tool_specs": json.dumps(tools),
    }
    render_preference_row(
        row,
        tokenizer,
        tools_field="tool_specs",
    )
    assert all(c.get("tools") == tools for c in tokenizer.calls)


_TEXT_WORDS = ("a", "b", "c", "d", "e", "f", "g")


@pytest.mark.parametrize(
    ("append_eos", "truncate"), [(True, True), (True, False), (False, True)], ids=["eos-capped", "eos-uncut", "no-eos"]
)
def test_text_batch_processor_matches_one_call_per_document(append_eos, truncate):
    """Each document's ids are its own tokenizer call's, capped at max_length with the EOS slot reserved, in document
    order; an empty or non-text document writes no row."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)
    texts = ["a b c d e f g", "", None, "b a", "g " * 9, "c d e f"]
    process = build_text_batch_processor(tokenizer, max_length=4, append_eos=append_eos, truncate=truncate)

    out = process(pa.table({"id": list(range(len(texts))), "text": texts}))

    eos = [tokenizer.eos_token_id] if append_eos else []
    expected = {"input_ids": [], "attention_mask": []}
    for text in filter(None, texts):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        ids = (ids[: 4 - len(eos)] if truncate else ids) + eos
        expected["input_ids"].append(ids)
        expected["attention_mask"].append([1] * len(ids))
    assert out.to_pydict() == expected
    assert out.schema.types == [pa.list_(pa.int32()), pa.list_(pa.int8())]


@pytest.mark.parametrize(("outside", "edge"), [(2**31, 2**31 - 1), (-(2**31) - 1, -(2**31))], ids=["above", "below"])
def test_text_batch_processor_refuses_a_token_id_int32_cannot_hold(monkeypatch, outside, edge):
    """The ids column is int32, as datasets' writer gives it: an id past either end raises instead of wrapping."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)
    process = build_text_batch_processor(tokenizer, max_length=8, append_eos=False)
    monkeypatch.setattr(text_rows, "_encode_in_backend", lambda tokenizer, texts: [[1, outside] for _ in texts])
    with pytest.raises(ValueError, match="int32"):
        process(pa.table({"text": ["a b"]}))
    monkeypatch.setattr(text_rows, "_encode_in_backend", lambda tokenizer, texts: [[1, edge] for _ in texts])
    assert process(pa.table({"text": ["a b"]})).column("input_ids").to_pylist() == [[1, edge]]


@pytest.mark.parametrize("dtype", [np.uint32, np.int64], ids=["gigatoken-uint32", "tokenizer-int64"])
def test_text_rows_are_the_same_whatever_width_the_encoder_gives(dtype):
    """gigatoken gives uint32 ids and the tokenizer's lists int64: an EOS id is written alike after both."""
    table = text_rows._build_rows_table(np.array([3, 1]), np.array([5, 6, 7, 8], dtype=dtype), 2, [-1])
    assert table.column("input_ids").to_pylist() == [[5, 6, -1], [8, -1]]


@pytest.mark.parametrize("encoded", [[[1, 2], None], [[1, None]]], ids=["text", "id"])
def test_text_batch_processor_refuses_a_none_from_the_tokenizer(monkeypatch, encoded):
    """Arrow reads a None text as no row and a None id as a null: either would bake silently."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)
    process = build_text_batch_processor(tokenizer, max_length=8, append_eos=False)
    monkeypatch.setattr(text_rows, "_encode_in_backend", lambda tokenizer, texts: encoded)
    with pytest.raises(ValueError, match="None"):
        process(pa.table({"text": ["a b", "c"]}))


def test_text_batch_processor_refuses_a_max_length_below_its_eos():
    with pytest.raises(ValueError, match="max_length"):
        build_text_batch_processor(word_level_tokenizer(_TEXT_WORDS), max_length=0, append_eos=True)
    build_text_batch_processor(word_level_tokenizer(_TEXT_WORDS), max_length=0, append_eos=True, truncate=False)


def test_text_batch_processor_writes_no_row_for_a_batch_without_the_text_field():
    """A missing ``text_field`` leaves every row out, so the bake's empty-split refusal names the field."""
    process = build_text_batch_processor(word_level_tokenizer(_TEXT_WORDS), max_length=8, text_field="body")
    assert process(pa.table({"text": ["a b", "c"]})).to_pydict() == {"input_ids": [], "attention_mask": []}


def test_text_row_costs_follow_the_rows_a_dataset_shows():
    """A shuffled or selected split reads through its indices: the costs line up with its rows, not the table's."""
    dataset = Dataset.from_dict({"text": ["a", "bb bb", None, "ccc ccc ccc", "é"]})
    for view in (dataset, dataset.shuffle(seed=3), dataset.select([4, 0, 3])):
        expected = [len((row["text"] or "").encode()) + 1 for row in view]
        assert text_row_costs(view, "text").tolist() == expected


def test_a_tokenizer_overriding_its_encode_step_is_called_once_per_document():
    """A model class overriding ``_encode_plus`` may treat a single text apart from a batch (CodeLlama splits
    ``<FILL_ME>`` out of a single string only), so the text map calls it once per document."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)

    class _SingleTextHook(type(tokenizer)):
        def _encode_plus(self, text, *args, **kwargs):
            encoded = super()._encode_plus(text, *args, **kwargs)
            if isinstance(text, str):
                encoded["input_ids"] = encoded["input_ids"][::-1]
            return encoded

    tokenizer.__class__ = _SingleTextHook
    texts = ["a b c", "d e f g"]
    out = build_text_batch_processor(tokenizer, max_length=8, append_eos=False)(pa.table({"text": texts}))

    per_document = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
    assert out.column("input_ids").to_pylist() == per_document
    assert tokenizer(texts, add_special_tokens=False)["input_ids"] != per_document  # the hook tells them apart


def test_text_batch_processor_writes_no_row_for_text_that_encodes_to_nothing():
    """Whitespace, or anything else the tokenizer reads as no token, writes no row without an EOS to carry."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)
    process = build_text_batch_processor(tokenizer, max_length=8, append_eos=False)
    out = process(pa.table({"text": ["a b", "   ", "\t\n"]}))
    assert out.column("input_ids").to_pylist() == [tokenizer("a b", add_special_tokens=False)["input_ids"]]


def test_text_batch_processor_reads_a_large_string_column_in_chunks():
    """A big split's text column can be large_string and come in several chunks, and any column reads as its Python
    values: one of integers writes no row, as a missing one does."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)
    process = build_text_batch_processor(tokenizer, max_length=8, append_eos=False)
    expected = tokenizer(["a b", "c"], add_special_tokens=False)["input_ids"]
    out = process(pa.table({"text": pa.chunked_array([["a b", None], ["", "c"]], type=pa.large_string())}))
    assert out.column("input_ids").to_pylist() == expected
    out = process(pa.table({"text": pa.array(["a b", None, "", "c"]).dictionary_encode()}))
    assert out.column("input_ids").to_pylist() == expected
    assert process(pa.table({"text": [1, 2]})).num_rows == 0


def test_the_backend_path_encodes_as_the_tokenizers_own_call_after_any_earlier_call():
    """A call with truncation or padding leaves that state on the Rust backend; the text map, reading the backend
    directly, must clear it as the tokenizer's own call does, and keep its special-token setting."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)
    tokenizer("a b c d e f g", truncation=True, max_length=2, padding="max_length")
    texts = ["a b c d e f g", "b <eos> c", "g g g g g g g g g"]
    for split_special_tokens in (False, True):
        tokenizer.split_special_tokens = split_special_tokens
        out = build_text_batch_processor(tokenizer, max_length=64, append_eos=False, truncate=False)(
            pa.table({"text": texts})
        )
        expected = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
        assert out.column("input_ids").to_pylist() == expected


def test_a_tokenizer_reading_its_encodings_its_own_way_goes_through_its_call():
    """The backend path reads the encodings itself, so a class overriding how the call reads them keeps its call."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)

    class _Remapped(type(tokenizer)):
        def _convert_encoding(self, encoding, **kwargs):
            converted, encodings = super()._convert_encoding(encoding, **kwargs)
            converted["input_ids"] = [[token + 1000 for token in ids] for ids in converted["input_ids"]]
            return converted, encodings

    tokenizer.__class__ = _Remapped
    texts = ["a b c", "d e"]
    out = build_text_batch_processor(tokenizer, max_length=8, append_eos=False)(pa.table({"text": texts}))
    assert out.column("input_ids").to_pylist() == tokenizer(texts, add_special_tokens=False)["input_ids"]


def test_an_encode_step_set_on_the_instance_is_honoured():
    tokenizer = word_level_tokenizer(_TEXT_WORDS)
    library_step = tokenizer._encode_plus

    def reversed_for_one_text(text, *args, **kwargs):
        encoded = library_step(text, *args, **kwargs)
        if isinstance(text, str):
            encoded["input_ids"] = encoded["input_ids"][::-1]
        return encoded

    tokenizer._encode_plus = reversed_for_one_text
    texts = ["a b c", "d e f g"]
    out = build_text_batch_processor(tokenizer, max_length=8, append_eos=False)(pa.table({"text": texts}))
    per_document = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
    assert out.column("input_ids").to_pylist() == per_document


def test_the_text_map_takes_the_backend_path_for_a_library_fast_tokenizer_and_says_so(caplog):
    tokenizer = word_level_tokenizer(_TEXT_WORDS)
    with caplog.at_level("INFO", logger="halo.data.pipeline.text_rows"):
        build_text_batch_processor(tokenizer, max_length=8)
    assert text_rows._batch_encoding(tokenizer) == "backend"
    assert "encodes each batch by backend" in caplog.text


def test_a_tokenizer_overriding_how_its_call_picks_truncation_goes_through_its_call():
    """The backend path clears truncation itself, so a class that picks truncation its own way keeps its call."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)

    class _Capped(type(tokenizer)):
        def _get_padding_truncation_strategies(self, *args, **kwargs):
            padding, _, max_length, rest = super()._get_padding_truncation_strategies(*args, **kwargs)
            return padding, TruncationStrategy.LONGEST_FIRST, 4, rest

    tokenizer.__class__ = _Capped
    texts = ["a b c d e f g", "g g g g g g"]
    out = build_text_batch_processor(tokenizer, max_length=64, append_eos=False, truncate=False)(
        pa.table({"text": texts})
    )
    assert text_rows._batch_encoding(tokenizer) == "call"
    assert out.column("input_ids").to_pylist() == tokenizer(texts, add_special_tokens=False)["input_ids"]


def test_a_step_set_after_the_processor_was_built_still_counts():
    tokenizer = word_level_tokenizer(_TEXT_WORDS)
    process = build_text_batch_processor(tokenizer, max_length=8, append_eos=False)
    library_step = tokenizer._encode_plus

    def reversed_for_one_text(text, *args, **kwargs):
        encoded = library_step(text, *args, **kwargs)
        if isinstance(text, str):
            encoded["input_ids"] = encoded["input_ids"][::-1]
        return encoded

    tokenizer._encode_plus = reversed_for_one_text
    texts = ["a b c", "d e f g"]
    per_document = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
    assert process(pa.table({"text": texts})).column("input_ids").to_pylist() == per_document


def test_a_tokenizer_overriding_its_call_is_called_once_per_document():
    """A class overriding ``__call__`` may treat one text and a batch apart too."""
    tokenizer = word_level_tokenizer(_TEXT_WORDS)

    class _SingleTextCall(type(tokenizer)):
        def __call__(self, text, *args, **kwargs):
            encoded = super().__call__(text, *args, **kwargs)
            if isinstance(text, str):
                encoded["input_ids"] = encoded["input_ids"][::-1]
            return encoded

    tokenizer.__class__ = _SingleTextCall
    texts = ["a b c", "d e f g"]
    out = build_text_batch_processor(tokenizer, max_length=8, append_eos=False)(pa.table({"text": texts}))
    assert out.column("input_ids").to_pylist() == [
        tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts
    ]


def test_the_text_batch_processor_cache_key_sees_every_captured_value(caplog, monkeypatch):
    """A captured value the key cannot fingerprint would leave stale rows after it changed, and warns."""
    monkeypatch.setattr(map_cache_key, "_unfingerprintable_warned", set())  # warned once per process otherwise
    process = build_text_batch_processor(word_level_tokenizer(_TEXT_WORDS), max_length=8)
    with caplog.at_level("WARNING", logger="halo.data.pipeline.map_cache_key"):
        map_cache_file_name("map", process, Dataset.from_dict({"text": ["a"]}), "text", {"batched": True})
    assert "cannot fingerprint" not in caplog.text


def test_prepare_generative_row_threads_tools():
    tokenizer = _RecordingTokenizer()
    tools = [{"type": "function", "function": {"name": "calc"}}]
    row = {
        "prompt": [{"role": "user", "content": "hi"}],
        "tools": tools,
    }
    prepare_generative_row(row, tokenizer, max_length=128, tools_field="tools")
    assert tokenizer.calls and tokenizer.calls[-1].get("tools") == tools


_EFFORT_ROW = {"messages": [{"role": "user", "content": "hi"}], "effort": "high"}


def test_the_row_level_renders_into_the_effort_template():
    """Dropped, the student would never see the level its row was collected at; undeclared or null, the row passes
    no level, and this template then states none."""
    tokenizer = word_level_tokenizer()
    tokenizer.chat_template = QWEN3_6_EFFORT_TEMPLATE.read_text()

    def render(row, **kwargs):
        return render_row_conversation(row, tokenizer, conversation_field="messages", **kwargs)

    assert LEVEL_LINES["high"] in render(_EFFORT_ROW, reasoning_effort_field="effort")
    plain = render(_EFFORT_ROW)
    assert "Reasoning effort" not in plain
    assert render({**_EFFORT_ROW, "effort": None}, reasoning_effort_field="effort") == plain


@pytest.mark.parametrize("cell", [2, ["high"], "", " "], ids=["int", "list", "empty", "blank"])
def test_a_level_that_is_not_a_non_blank_string_is_refused_naming_the_column(cell):
    """A blank level would still render: gpt-oss writes ``Reasoning: `` with nothing after it."""
    with pytest.raises(ValueError, match=r"reasoning_effort_field='effort' holds the cell .* Store each level as a"):
        render_row_conversation(
            {**_EFFORT_ROW, "effort": cell},
            _RecordingTokenizer(),
            conversation_field="messages",
            reasoning_effort_field="effort",
        )


def test_build_chat_row_processor_threads_the_level():
    tokenizer = _RecordingTokenizer()
    build_chat_row_processor(
        tokenizer=tokenizer,
        max_length=128,
        conversation_field="messages",
        reasoning_effort_field="effort",
        eos_token_ids=frozenset(),
    )(_EFFORT_ROW)
    assert tokenizer.calls[-1].get("reasoning_effort") == "high"


_EFFORT_PAIR = {
    "prompt": [{"role": "user", "content": "q"}],
    "chosen": [{"role": "assistant", "content": "a1"}],
    "rejected": [{"role": "assistant", "content": "a2"}],
    "effort": "medium",
}


def test_the_preference_maps_hand_their_renders_the_level_column(monkeypatch, tmp_path):
    """A row render learns the level column only from its map, so a map dropping it renders every row without one."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    split = Dataset.from_list([_EFFORT_PAIR])
    pairs, generative = _RecordingTokenizer(), _RecordingTokenizer()
    prepare_preference_datasets(split, split, pairs, num_proc=1, reasoning_effort_field="effort")
    prepare_generative_dataset(split, generative, max_prompt_length=128, num_proc=1, reasoning_effort_field="effort")
    assert {call.get("reasoning_effort") for call in pairs.calls} == {"medium"}
    assert {call.get("reasoning_effort") for call in generative.calls} == {"medium"}


def _stub_process_vlm(conversation, system_prompt=None, model_supports_system_role=True):
    return list(conversation), []


@pytest.fixture
def _passthrough_vlm_conversation(monkeypatch):
    """Swap the image extractor for a passthrough, so these row-shape tests need no real PIL payloads."""
    monkeypatch.setattr(vlm_rows, "extract_conversation_images", _stub_process_vlm)


def test_vlm_processor_emits_tools_json_when_field_set(_passthrough_vlm_conversation):
    tools = [{"type": "function", "function": {"name": "calc"}}]
    processor = build_vlm_row_processor(conversation_field="messages", tools_field="tools")
    row = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools,
    }
    example = processor(row)
    assert example["tools_json"] is not None
    assert json.loads(example["tools_json"]) == tools


def test_vlm_processor_passes_through_json_string_tools(_passthrough_vlm_conversation):
    tools_str = json.dumps([{"type": "function", "function": {"name": "calc"}}])
    processor = build_vlm_row_processor(conversation_field="messages", tools_field="tools")
    row = {
        "messages": [{"role": "user", "content": "hi"}],
        "tools": tools_str,
    }
    example = processor(row)
    # Stored verbatim, so a round trip yields the original list and not a string of a string.
    assert example["tools_json"] == tools_str
    assert isinstance(json.loads(example["tools_json"]), list)


def test_vlm_processor_omits_tools_json_when_field_unset(_passthrough_vlm_conversation):
    """tools_json is always present (schema stable) and None when no tools."""
    processor = build_vlm_row_processor(conversation_field="messages")
    row = {"messages": [{"role": "user", "content": "hi"}]}
    example = processor(row)
    assert "tools_json" in example
    assert example["tools_json"] is None


def test_vlm_processor_handles_missing_tools_column(_passthrough_vlm_conversation):
    processor = build_vlm_row_processor(conversation_field="messages", tools_field="tools")
    row = {"messages": [{"role": "user", "content": "hi"}]}
    example = processor(row)
    assert example["tools_json"] is None


def test_vlm_processor_carries_the_row_level(_passthrough_vlm_conversation):
    """Always present (schema stable), and None unless the field is declared."""
    declared = build_vlm_row_processor(conversation_field="messages", reasoning_effort_field="effort")
    assert declared(_EFFORT_ROW)["reasoning_effort"] == "high"
    assert build_vlm_row_processor(conversation_field="messages")(_EFFORT_ROW)["reasoning_effort"] is None


class _StubDataset:
    """Stand-in that satisfies map_cache_file_name's fingerprinting needs."""

    _fingerprint = "abc123"

    def __len__(self):
        return 10


def test_cache_key_extras_change_filename():
    def fn(row):
        return row

    ds = _StubDataset()
    name_a = map_cache_file_name(
        "map",
        fn,
        ds,
        "desc",
        {},
        cache_key_extras={"tools_field": None},
    )
    name_b = map_cache_file_name(
        "map",
        fn,
        ds,
        "desc",
        {},
        cache_key_extras={"tools_field": "tools"},
    )
    assert name_a != name_b, f"Expected different cache names when tools_field flips, both got '{name_a}'"


def test_cache_key_extras_stable_for_same_inputs():
    def fn(row):
        return row

    ds = _StubDataset()
    extras = {"tools_field": "tools", "system_prompt": "hello"}
    name_1 = map_cache_file_name("map", fn, ds, "desc", {}, cache_key_extras=extras)
    name_2 = map_cache_file_name("map", fn, ds, "desc", {}, cache_key_extras=extras)
    assert name_1 == name_2


def test_cache_key_extras_none_matches_empty_dict():
    def fn(row):
        return row

    ds = _StubDataset()
    name_none = map_cache_file_name("map", fn, ds, "desc", {}, cache_key_extras=None)
    name_empty = map_cache_file_name("map", fn, ds, "desc", {}, cache_key_extras={})
    assert name_none == name_empty


class _StubTokenizer:
    def __init__(self, name_or_path, vocab_size):
        self.name_or_path = name_or_path
        self.vocab_size = vocab_size
        self.bos_token = None

    def __len__(self):
        return self.vocab_size

    def __call__(self, text, **kwargs):
        return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}

    def apply_chat_template(self, *args, **kwargs):
        return "x"


def test_closure_tokenizer_changes_cache_filename():
    """The processor captures the tokenizer as a free variable, invisible to the source hash and fn_kwargs, so a
    262k-vocab tokenizer's IDs would be reused for a 201k-vocab model and gather out of bounds at the first step."""
    ds = _StubDataset()
    proc_a = build_chat_row_processor(
        tokenizer=_StubTokenizer("modelA", 201088),
        max_length=4096,
        conversation_field="conversation",
        eos_token_ids=frozenset(),
    )
    proc_b = build_chat_row_processor(
        tokenizer=_StubTokenizer("modelB", 262155),
        max_length=4096,
        conversation_field="conversation",
        eos_token_ids=frozenset(),
    )
    name_a = map_cache_file_name("map", proc_a, ds, "Processing dataset", {})
    name_b = map_cache_file_name("map", proc_b, ds, "Processing dataset", {})
    assert name_a != name_b, f"Different tokenizers collided on '{name_a}'"


def test_closure_max_length_changes_cache_filename():
    ds = _StubDataset()
    tok = _StubTokenizer("modelA", 201088)
    proc_short = build_chat_row_processor(
        tokenizer=tok,
        max_length=4096,
        conversation_field="conversation",
        eos_token_ids=frozenset(),
    )
    proc_long = build_chat_row_processor(
        tokenizer=tok,
        max_length=36000,
        conversation_field="conversation",
        eos_token_ids=frozenset(),
    )
    name_short = map_cache_file_name("map", proc_short, ds, "Processing dataset", {})
    name_long = map_cache_file_name("map", proc_long, ds, "Processing dataset", {})
    assert name_short != name_long, f"max_length change collided on '{name_short}'"


def test_closure_chat_template_changes_cache_filename():
    """An override replaces tokenizer.chat_template in place and the closure fingerprint keys the tokenizer by
    identity, so the template must be folded in."""
    ds = _StubDataset()
    tok_a = _StubTokenizer("modelA", 201088)
    tok_a.chat_template = "{{ messages }}"
    tok_b = _StubTokenizer("modelA", 201088)
    tok_b.chat_template = "{{ messages }}<|eot|>"
    proc_a = build_chat_row_processor(
        tokenizer=tok_a, max_length=4096, conversation_field="conversation", eos_token_ids=frozenset()
    )
    proc_b = build_chat_row_processor(
        tokenizer=tok_b, max_length=4096, conversation_field="conversation", eos_token_ids=frozenset()
    )
    name_a = map_cache_file_name("map", proc_a, ds, "Processing dataset", {})
    name_b = map_cache_file_name("map", proc_b, ds, "Processing dataset", {})
    assert name_a != name_b, f"chat_template change collided on '{name_a}'"


def test_closure_fingerprint_deterministic():
    ds = _StubDataset()

    def mk():
        return build_chat_row_processor(
            tokenizer=_StubTokenizer("modelA", 201088),
            max_length=4096,
            conversation_field="conversation",
            eos_token_ids=frozenset(),
        )

    name_1 = map_cache_file_name("map", mk(), ds, "Processing dataset", {})
    name_2 = map_cache_file_name("map", mk(), ds, "Processing dataset", {})
    assert name_1 == name_2


def test_the_text_render_cache_key_changes_with_the_level_column():
    """The SFT map keys on ``text_render_kwargs``, so a run switching the level column must not reuse rows rendered
    without it."""

    def cache_name(reasoning_effort_field):
        args = SimpleNamespace(
            conversation_field="conversation",
            system_prompt=None,
            model_supports_system_role=True,
            interleaved_thinking=False,
            tools_field=None,
            reasoning_effort_field=reasoning_effort_field,
        )
        render_kwargs = text_render_kwargs(args)
        processor = build_chat_row_processor(
            tokenizer=_StubTokenizer("modelA", 201088), max_length=4096, eos_token_ids=frozenset(), **render_kwargs
        )
        return map_cache_file_name(
            "map", processor, _StubDataset(), "Processing dataset", {}, cache_key_extras=render_kwargs
        )

    assert len({cache_name(None), cache_name("effort"), cache_name("level")}) == 3


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
