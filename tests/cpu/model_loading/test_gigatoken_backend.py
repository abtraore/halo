#!/usr/bin/env python3
"""The gigatoken tokenizer backend. Equivalence-probe tests drive a fake backend, so the guard is pinned without the
optional extra."""

import gc
import pickle
import subprocess
import sys
import types
import unicodedata
import weakref

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset
from PIL import Image
from tokenizers import AddedToken, Regex, normalizers, pre_tokenizers
from tokenizers import Tokenizer as RustTokenizer
from tokenizers.models import BPE, WordLevel

from halo.data.pipeline.text_rows import build_text_batch_processor, warm_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset, warm_tokenization
from halo.distributed.tensor_parallel.hf_plan import is_input_embedding_tp_sharded
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading.tokenizer_backend import (
    TOKENIZER_BACKENDS,
    GigatokenTokenizerProxy,
    install_processor_backend,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_setup import configure_run_tokenizer
from tests.common.models import GEMMA4_26B_A4B, INKLING_SMALL, PINNED_REVISIONS, QWEN2_5_VL_3B, QWEN3_0_6B
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tokenizers import load_cached_processor, load_cached_tokenizer

MODEL_NAME = QWEN3_0_6B
VLM_MODEL_NAME = QWEN2_5_VL_3B
VLM_MODEL_REVISION = PINNED_REVISIONS[QWEN2_5_VL_3B]


class PreprocessingArgsStub:
    pad_token = bos_token = eos_token = chat_template = added_special_tokens = reasoning_effort_field = None
    force_chat_template = False

    def __init__(self, tokenizer_backend: str) -> None:
        self.tokenizer_backend = tokenizer_backend


CONVERSATIONS = [
    [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm doing well, thank you! Ünïcodé 🚀"},
    ],
    [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "2+2 equals 4."},
    ],
]


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="tokenizer_backend"):
        resolve_tokenizer_backend(object(), "typo")


def test_hf_backend_is_passthrough():
    """No wrapping, no probes."""
    sentinel = object()
    assert resolve_tokenizer_backend(sentinel, "hf") is sentinel


def test_vlm_processor_backend_parity():
    """Image pads included, with pixel_values and grid identical."""
    pytest.importorskip("gigatoken")

    processor = load_cached_processor(VLM_MODEL_NAME, revision=VLM_MODEL_REVISION)

    img = Image.fromarray(np.full((64, 64, 3), [100, 150, 200], dtype=np.uint8))
    conv = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color? Ünïcodé 🚀"}]},
        {"role": "assistant", "content": "Blue-ish."},
    ]
    text = processor.apply_chat_template(conv, tokenize=False)
    base = processor(text=[text], images=[img], return_tensors="pt")

    install_processor_backend(processor, "gigatoken")
    swapped = processor(text=[text], images=[img], return_tensors="pt")

    assert swapped["input_ids"].tolist() == base["input_ids"].tolist()
    assert (swapped["pixel_values"] == base["pixel_values"]).all()
    assert swapped["image_grid_thw"].tolist() == base["image_grid_thw"].tolist()


def test_proxy_matches_hf_tokenizer():
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    rendered = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    for text in (rendered, "plain text with numbers 12345", "Ünïcodé — em—dash… 🚀🔥"):
        for add_special_tokens in (False, True):
            expected = tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
            actual = list(proxy(text, add_special_tokens=add_special_tokens)["input_ids"])
            assert actual == expected, f"proxy diverges on {text[:40]!r}"

    expected = tokenizer(rendered, truncation=True, max_length=16)["input_ids"]
    actual = list(proxy(rendered, truncation=True, max_length=16)["input_ids"])
    assert actual == expected, "proxy diverges under truncation"

    # The dataset cache fingerprint reads these off the tokenizer.
    assert proxy.name_or_path == tokenizer.name_or_path
    assert proxy.vocab_size == tokenizer.vocab_size
    assert len(proxy) == len(tokenizer)
    assert proxy.chat_template == tokenizer.chat_template
    assert proxy.eos_token_id == tokenizer.eos_token_id


def test_proxy_pickle_roundtrip():
    """datasets.map workers pickle the processor closure; the Rust backend is dropped and rebuilt lazily."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    restored = pickle.loads(pickle.dumps(proxy))
    text = tokenizer.apply_chat_template(CONVERSATIONS[1], tokenize=False)
    assert list(restored(text)["input_ids"]) == tokenizer(text)["input_ids"]


def test_proxy_transparency():
    """Attribute writes must reach the wrapped tokenizer so its bound methods see them."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    assert isinstance(proxy, type(tokenizer))

    original_side = tokenizer.padding_side
    proxy.padding_side = "left"
    assert tokenizer.padding_side == "left"
    tokenizer.padding_side = original_side

    assert resolve_tokenizer_backend(proxy, "gigatoken") is proxy


def test_configure_run_tokenizer_resolves_backend():
    """The single seam through which every training script gets the proxy."""
    pytest.importorskip("gigatoken")

    tokenizer = load_cached_tokenizer(MODEL_NAME)
    hf_args = PreprocessingArgsStub("hf")
    assert (
        configure_run_tokenizer(hf_args, None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded)
        is tokenizer
    )

    proxy = configure_run_tokenizer(
        PreprocessingArgsStub("gigatoken"), None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded
    )
    assert type(proxy) is GigatokenTokenizerProxy
    text = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    assert list(proxy(text)["input_ids"]) == tokenizer(text)["input_ids"]


@pytest.mark.parametrize("mode", ["chat", "text"])
def test_tokenize_dataset_backend_parity(mode):
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)

    if mode == "chat":
        dataset = Dataset.from_dict({"conversation": CONVERSATIONS})
        # The config default is the training-side "prompt"; this fixture names its column otherwise.
        extra = {"conversation_field": "conversation"}
    else:
        dataset = Dataset.from_dict({"text": ["A raw pretraining document.\n\nWith newlines.", "Another one. 🚀"]})
        extra = {"mode": "text"}

    results = {}
    for backend in TOKENIZER_BACKENDS:
        config = PreprocessingConfig(
            model_name_or_path=MODEL_NAME,
            max_length=512,
            tokenizer_backend=backend,
            **extra,
        )
        tokenized = tokenize_dataset(dataset, tokenizer, config)
        results[backend] = tokenized[:]

    assert results["gigatoken"]["input_ids"] == results["hf"]["input_ids"]
    assert results["gigatoken"] == results["hf"], "the backends baked different columns"


class _FakeGigatoken:
    """``corrupt=None`` is a faithful backend. Its encode reads a copy of the backend taken at construction, as
    gigatoken builds its own tables, so a token added to the tokenizer later reaches it only through a rebuild, and
    returns uint32 ids as gigatoken does. ``corrupt_encode(text, ids, previous)`` alters ``encode``'s ids for a text
    given the text encoded just before it, as a pretoken cache would; ``refuse`` raises at construction, as gigatoken
    does for a pre-tokenizer it does not implement. ``built`` counts the tokenizers it built. Its encode takes a text's
    UTF-8 bytes, as the text encoder hands them over, and ``encoded`` lists the texts."""

    def __init__(self, corrupt=None, corrupt_encode=None, refuse=False):
        self._corrupt = corrupt
        self._corrupt_encode = corrupt_encode
        self.encoded = []
        self.built = 0
        outer = self

        class Tokenizer:
            def __init__(self, hf):
                if refuse:
                    raise RuntimeError("Unknown pre_tokenizer Split regexes")
                outer.built += 1
                self._hf = hf
                self._copy = RustTokenizer.from_str(hf.backend_tokenizer.to_str())
                self._copy.no_truncation()
                self._copy.no_padding()

            def as_hf(self):
                def _encode(text, **kwargs):
                    out = dict(self._hf(text, **kwargs))
                    if outer._corrupt is not None:
                        out["input_ids"] = outer._corrupt(list(out["input_ids"]), kwargs)
                    return out

                return _encode

            def encode(self, document):
                text = document.decode()
                previous = outer.encoded[-1] if outer.encoded else None
                outer.encoded.append(text)
                ids = self._copy.encode(text, add_special_tokens=False).ids
                if outer._corrupt_encode is not None:
                    ids = outer._corrupt_encode(text, ids, previous)
                return np.array(ids, dtype=np.uint32)

        self.Tokenizer = Tokenizer


def test_a_faithful_backend_is_accepted_without_the_package(monkeypatch):
    """Anti-vacuity: a verifier rejecting everything could not pass both tests."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = tb.resolve_tokenizer_backend(tokenizer, "gigatoken")
    assert type(resolved) is tb.GigatokenTokenizerProxy


def test_a_backend_that_diverges_only_under_truncation_is_rejected(monkeypatch):
    """One token off at the ``max_length`` boundary silently shifts every label in a packed dataset."""
    monkeypatch.setattr(
        tb, "gigatoken", _FakeGigatoken(corrupt=lambda ids, kw: ids[:-1] if kw.get("truncation") and ids else ids)
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


def test_a_backend_that_diverges_on_special_tokens_is_rejected(monkeypatch):
    """Mishandled BOS/EOS shifts every sequence by one token."""
    monkeypatch.setattr(
        tb,
        "gigatoken",
        _FakeGigatoken(corrupt=lambda ids, kw: ([0] + ids) if kw.get("add_special_tokens") else ids),
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


def test_a_backend_that_diverges_only_on_a_batch_is_rejected(monkeypatch):
    """The text bake encodes a whole map batch in one call, so a backend faithful one text at a time but not on a
    batch would bake shifted rows."""
    monkeypatch.setattr(
        tb,
        "gigatoken",
        _FakeGigatoken(
            corrupt=lambda ids, kw: [row[::-1] for row in ids] if ids and isinstance(ids[0], list) else ids
        ),
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="on a batch"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


_WORDS = ("a", "b", "c", "d", "e", "f", "g", "Ġ")
_TEXTS = ["a b c d", "g f", "e e e e e e", "c <eos> d", "c<eos>d", "acb A,b", "A B"]


class _Lowercase:
    def normalize(self, normalized):
        normalized.lowercase()


class _SpaceSplit:
    def pre_tokenize(self, pretok):
        pretok.split(lambda _, piece: piece.split(" ", "removed"))


def _gpt4_style(**byte_level):
    return pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\s+"), "isolated"),
            pre_tokenizers.ByteLevel(**{"add_prefix_space": False, "use_regex": False, **byte_level}),
        ]
    )


def _tokenizer(words=_WORDS):
    """A word-level tokenizer on a pre-tokenizer shape gigatoken reads alike: words and whitespace runs split apart,
    each space then mapped to Ġ."""
    tokenizer = word_level_tokenizer(words)
    tokenizer.backend_tokenizer.pre_tokenizer = _gpt4_style()
    return tokenizer


def _hf_ids(tokenizer, texts):
    return tokenizer(texts, add_special_tokens=False)["input_ids"]


def _utf8(texts):
    """Each text's UTF-8 bytes, as the text map hands them to the encoder."""
    return [text.encode() for text in texts]


def _rows(encoded):
    """The text encoder's id counts and ids, one list per text."""
    lengths, ids = encoded
    ends = np.cumsum(lengths)
    return [ids[end - length : end].tolist() for length, end in zip(lengths, ends, strict=True)]


def _set_backend(tokenizer, part, value):
    setattr(tokenizer.backend_tokenizer, part, value)


def _swap_word_ids(tokenizer, first, second):
    """Replace the model in place by one of the same type, size and options with two words' ids swapped: the same
    encoding state, as no probe holds either word."""
    vocab = tokenizer.backend_tokenizer.get_vocab(with_added_tokens=False)
    vocab[first], vocab[second] = vocab[second], vocab[first]
    tokenizer.backend_tokenizer.model = WordLevel(vocab, unk_token="<unk>")


def _set_gemma4_shape(
    tokenizer,
    *,
    normalizer=None,
    split=" ",
    behavior="merged_with_previous",
    invert=False,
    missing_bytes=(),
    **model_options,
):
    """Gemma 4's shape on ``tokenizer``, but for what the keywords change: a Replace of each space by U+2581 (else
    ``normalizer``), a Split on the space merged with the previous piece, and a BPE model with byte fallback over the
    characters of ``_TEXTS``, U+2581 and a token for each byte but ``missing_bytes``."""
    pieces = sorted({character for text in [*_TEXTS, "\u2581"] for character in text})
    pieces += [f"<0x{byte:02X}>" for byte in range(256) if byte not in missing_bytes]
    vocab = {"<unk>": 0, "<eos>": 1, **{piece: index for index, piece in enumerate(pieces, start=2)}}
    _set_backend(tokenizer, "normalizer", normalizers.Replace(" ", "\u2581") if normalizer is None else normalizer)
    _set_backend(tokenizer, "pre_tokenizer", pre_tokenizers.Split(split, behavior, invert=invert))
    _set_backend(tokenizer, "model", BPE(vocab, [], unk_token="<unk>", **{"byte_fallback": True, **model_options}))


def test_the_text_encoder_is_built_where_gigatoken_matches_every_probe(monkeypatch):
    """Anti-vacuity for the refusals below: a faithful backend gives an encoder, and it encodes as the tokenizer."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = _tokenizer()
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    assert encoder is not None and encoder.is_built_for(tokenizer)
    assert _rows(encoder(_utf8(_TEXTS))) == _hf_ids(tokenizer, _TEXTS)


@pytest.mark.parametrize(
    "corrupt_encode",
    [
        pytest.param(lambda text, ids, previous: ids[:-1] if "\u200b" in text else ids, id="one-probe"),
        # The added-token probe comes last, so only the probes encoded in reverse follow it.
        pytest.param(
            lambda text, ids, previous: ids[::-1] if previous and "x<eos>y" in previous else ids,
            id="after-a-later-probe",
        ),
        pytest.param(lambda text, ids, previous: ids[:-1] if "x<eos>y" in text else ids, id="added-token-in-a-word"),
    ],
)
def test_no_text_encoder_where_gigatoken_differs_on_a_probe(monkeypatch, corrupt_encode):
    """One token off on one probe, or a probe that encodes otherwise after another text has filled gigatoken's cache,
    keeps the HF encode."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken(corrupt_encode=corrupt_encode))
    assert tb.build_gigatoken_text_encoder(_tokenizer()) is None


def test_an_added_token_newer_than_python_unicode_is_still_probed_on_gigatoken(monkeypatch):
    """The encoder routes a text holding a code point Python's Unicode database leaves unassigned to the tokenizer, so a
    probe read through it would never reach gigatoken on such an added token."""
    added = "<\u088f>"
    monkeypatch.setattr(
        tb,
        "gigatoken",
        _FakeGigatoken(corrupt_encode=lambda text, ids, previous: ids[:-1] if f"x{added}y" in text else ids),
    )
    tokenizer = _tokenizer()
    tokenizer.add_tokens([added])
    assert tb.build_gigatoken_text_encoder(tokenizer) is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param(
            lambda tokenizer: tokenizer.add_tokens([AddedToken("zz", single_word=True)]),
            "single_word",
            id="single-word",
        ),
        pytest.param(
            lambda tokenizer: (
                _set_backend(tokenizer, "normalizer", normalizers.Replace("é", "e")),
                tokenizer.add_tokens([AddedToken("zz", normalized=True)]),
            ),
            "normalized text",
            id="normalized-added-token",
        ),
        pytest.param(
            lambda tokenizer: _set_backend(
                tokenizer, "normalizer", normalizers.Sequence([normalizers.Strip(), normalizers.NFC()])
            ),
            "holds NFC",
            id="nfc-in-a-sequence",
        ),
        *(
            pytest.param(
                lambda tokenizer, form=form: _set_backend(tokenizer, "normalizer", getattr(normalizers, form)()),
                f"holds {form}",
                id=f"{form.lower()}-alone",
            )
            for form in ("NFKC", "NFD", "NFKD")
        ),
        pytest.param(
            lambda tokenizer: _set_backend(
                tokenizer,
                "pre_tokenizer",
                pre_tokenizers.Sequence(
                    [pre_tokenizers.Split(" ", "removed"), pre_tokenizers.CharDelimiterSplit("|")]
                ),
            ),
            "Sequence[Split, CharDelimiterSplit]",
            id="pre-tokenizer-step-gigatoken-drops",
        ),
        pytest.param(
            lambda tokenizer: _set_backend(
                tokenizer, "pre_tokenizer", pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
            ),
            "pre-tokenizer ByteLevel",
            id="byte-level-alone-without-its-regex",
        ),
        pytest.param(
            lambda tokenizer: _set_backend(tokenizer, "pre_tokenizer", _gpt4_style(use_regex=True)),
            "Sequence[Split, ByteLevel]",
            id="byte-level-regex-after-a-split",
        ),
        pytest.param(
            lambda tokenizer: _set_backend(
                tokenizer,
                "pre_tokenizer",
                pre_tokenizers.Sequence(
                    [
                        pre_tokenizers.Split(Regex(r"\s+"), "contiguous"),
                        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
                    ]
                ),
            ),
            "Sequence[Split, ByteLevel]",
            id="split-not-isolating",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, normalizer=normalizers.Replace(" ", "\u2581 ")),
            "pre-tokenizer Split",
            id="space-split-behind-a-replace-keeping-spaces",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, normalizer=normalizers.Replace("x", "\u2581")),
            "pre-tokenizer Split",
            id="space-split-behind-a-replace-of-another-character",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(
                tokenizer,
                normalizer=normalizers.Sequence([normalizers.Replace(" ", "\u2581"), normalizers.Replace("\t", " ")]),
            ),
            "pre-tokenizer Split",
            id="space-split-behind-a-sequence-putting-spaces-back",
        ),
        pytest.param(
            lambda tokenizer: (_set_gemma4_shape(tokenizer), _set_backend(tokenizer, "normalizer", None)),
            "pre-tokenizer Split",
            id="space-split-without-a-normalizer",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, split="x"),
            "pre-tokenizer Split",
            id="split-on-another-character",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, split="x", normalizer=normalizers.Replace("x", "\u2581")),
            "pre-tokenizer Split",
            id="idle-split-on-another-character",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, behavior="isolated"),
            "pre-tokenizer Split",
            id="idle-split-isolating",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, invert=True),
            "pre-tokenizer Split",
            id="inverted-space-split",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, byte_fallback=False),
            "pre-tokenizer Split",
            id="idle-split-without-byte-fallback",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, ignore_merges=True),
            "ignore_merges",
            id="byte-fallback-ignoring-merges",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, missing_bytes=(0xFF,)),
            "lacks a byte token",
            id="byte-fallback-lacking-a-byte-past-ascii",
        ),
        pytest.param(
            lambda tokenizer: _set_gemma4_shape(tokenizer, missing_bytes=(0x51,)),
            "lacks a byte token",
            id="byte-fallback-lacking-an-ascii-character",
        ),
        pytest.param(
            lambda tokenizer: (
                _set_gemma4_shape(tokenizer, missing_bytes=(0x51,)),
                tokenizer.add_tokens([AddedToken("<0x51>", normalized=False)]),
            ),
            "lacks a byte token",
            id="byte-token-only-added",
        ),
        pytest.param(lambda tokenizer: setattr(tokenizer, "split_special_tokens", True), "split_special", id="split"),
        pytest.param(
            lambda tokenizer: _set_backend(
                tokenizer, "model", BPE({"<unk>": 0, "<eos>": 1, "a": 2, "b": 3, "ab": 4}, [("a", "b")], dropout=0.5)
            ),
            "dropout",
            id="bpe-dropout",
        ),
        pytest.param(
            lambda tokenizer: _set_backend(
                tokenizer,
                "model",
                BPE(
                    {"<unk>": 0, "<eos>": 1, "a": 2, "##b": 3, "ab": 4}, [("a", "##b")], continuing_subword_prefix="##"
                ),
            ),
            "continuing_subword_prefix",
            id="bpe-word-pieces",
        ),
        pytest.param(
            lambda tokenizer: _set_backend(tokenizer, "normalizer", normalizers.Normalizer.custom(_Lowercase())),
            "custom",
            id="custom-normalizer",
        ),
        pytest.param(
            lambda tokenizer: _set_backend(
                tokenizer, "pre_tokenizer", pre_tokenizers.PreTokenizer.custom(_SpaceSplit())
            ),
            "custom",
            id="custom-pre-tokenizer",
        ),
    ],
)
def test_no_text_encoder_for_a_setting_gigatoken_does_not_follow(monkeypatch, caplog, change, reason):
    """gigatoken matches every added token whole, anywhere and on the raw text, and takes every merge, so a tokenizer
    set otherwise keeps the HF encode, whatever the probes show (the fake here is faithful on every one)."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = _tokenizer()
    change(tokenizer)
    with caplog.at_level("INFO", logger=tb.__name__):
        assert tb.build_gigatoken_text_encoder(tokenizer) is None
    assert reason in caplog.text


@pytest.mark.parametrize("missing_bytes", [(), (0x61,)], ids=["every-byte-token", "a-piece-for-its-byte"])
def test_a_split_its_normalizer_leaves_nothing_to_match_keeps_gigatoken(monkeypatch, missing_bytes):
    """A Split on the space a Replace has already turned into U+2581 never matches: Gemma 4's shape, with byte
    fallback, gets a text encoder. An ASCII character that is a token of its own needs no byte token."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = _tokenizer()
    _set_gemma4_shape(tokenizer, missing_bytes=missing_bytes)
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    assert encoder is not None
    assert _rows(encoder(_utf8(_TEXTS))) == _hf_ids(tokenizer, _TEXTS)


def test_ignore_merges_without_byte_fallback_keeps_gigatoken(monkeypatch):
    """gigatoken's byte-level backend reads ignore_merges, so a BPE model without byte fallback that sets it gets a text
    encoder."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = _tokenizer()
    vocab = {"<unk>": 0, "<eos>": 1, **{word: index for index, word in enumerate(_WORDS, start=2)}}
    _set_backend(tokenizer, "model", BPE(vocab, [], unk_token="<unk>", ignore_merges=True))
    assert tb.build_gigatoken_text_encoder(tokenizer) is not None


def test_no_text_encoder_without_gigatoken_or_where_it_refuses_the_tokenizer(monkeypatch):
    monkeypatch.setattr(tb, "gigatoken", None)
    assert tb.build_gigatoken_text_encoder(_tokenizer()) is None
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken(refuse=True))
    assert tb.build_gigatoken_text_encoder(_tokenizer()) is None


def test_a_text_holding_a_code_point_newer_than_python_unicode_takes_the_tokenizer(monkeypatch):
    """gigatoken's regex classes letters and digits of Unicode 17.0 (U+088F, an Arabic letter) that the tokenizers
    library's does not: a text holding one is encoded by the tokenizer, the rest of its batch by gigatoken."""
    fake = _FakeGigatoken(corrupt_encode=lambda text, ids, previous: ids[::-1] if "\u088f" in text else ids)
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    texts = ["a b", "\u088f a b", "c d"]
    fake.encoded.clear()
    assert _rows(encoder(_utf8(texts))) == _hf_ids(tokenizer, texts)
    assert _rows(encoder(_utf8(texts[1:2]))) == _hf_ids(tokenizer, texts[1:2])
    assert fake.encoded == ["a b", "c d"]
    assert [fake.Tokenizer(tokenizer).encode(text.encode()).tolist() for text in texts] != _hf_ids(tokenizer, texts)


def test_a_text_not_in_nfc_takes_the_tokenizer_under_nfc(monkeypatch):
    """Under NFC alone, a text not in NFC already (U+0301 after a, which NFC composes) and a text holding a code point
    newer than Python's Unicode database, both of which gigatoken reads otherwise here, are encoded by the tokenizer, the
    rest of their batch by gigatoken, a text in NFC past ASCII included."""
    corrupted = ("a\u0301 b", "\u088f b")
    assert not unicodedata.is_normalized("NFC", corrupted[0]) and unicodedata.is_normalized("NFC", corrupted[1])
    fake = _FakeGigatoken(corrupt_encode=lambda text, ids, previous: ids[::-1] if text in corrupted else ids)
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    _set_backend(tokenizer, "normalizer", normalizers.NFC())
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    texts = ["a b", *corrupted, "\u00e1 b", "c d"]
    fake.encoded.clear()
    assert _rows(encoder(_utf8(texts))) == _hf_ids(tokenizer, texts)
    assert fake.encoded == ["a b", "\u00e1 b", "c d"]
    rebuilt = fake.Tokenizer(tokenizer)
    assert [rebuilt.encode(text.encode()).tolist() for text in corrupted] != _hf_ids(tokenizer, list(corrupted))


def test_a_batch_wholly_for_the_tokenizer_or_empty_gives_its_ids(monkeypatch):
    """Under NFC alone, a batch whose every text takes the tokenizer sends gigatoken nothing, and an empty batch gives
    no ids."""
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    _set_backend(tokenizer, "normalizer", normalizers.NFC())
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    texts = ["a\u0301 b", "\u088f b"]
    fake.encoded.clear()
    assert _rows(encoder(_utf8(texts))) == _hf_ids(tokenizer, texts)
    assert fake.encoded == []
    lengths, ids = encoder([])
    assert lengths.size == 0 and ids.size == 0


def test_a_text_not_in_nfc_stays_on_gigatoken_without_nfc(monkeypatch):
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    encoder = tb.build_gigatoken_text_encoder(_tokenizer())
    fake.encoded.clear()
    encoder(_utf8(["a\u0301 b"]))
    assert fake.encoded == ["a\u0301 b"]


def test_a_pickled_text_encoder_rebuilds_for_the_state_it_was_verified_on(monkeypatch):
    """A map worker started by spawn unpickles the encoder with its tokenizer: it rebuilds the Rust side, still knows
    the tokenizer as the one it was verified on, and a tokenizer changed before the pickle does not pass."""
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    restored_tokenizer, restored = pickle.loads(pickle.dumps((tokenizer, encoder)))
    assert restored._encoder is None and restored.is_built_for(restored_tokenizer)
    fake.encoded.clear()
    assert _rows(restored(_utf8(_TEXTS))) == _hf_ids(tokenizer, _TEXTS)
    assert fake.encoded == _TEXTS
    tokenizer.add_tokens(["c d"])
    changed_tokenizer, changed = pickle.loads(pickle.dumps((tokenizer, encoder)))
    assert not changed.is_built_for(changed_tokenizer)


def test_only_the_next_text_encoder_build_takes_the_gigatoken_tokenizer_built_ahead(monkeypatch):
    """A later build reads the tokenizer anew, so a model replaced in place after the first build reaches its ids."""
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    tb.warm_gigatoken_text_encoder(tokenizer)
    first = tb.build_gigatoken_text_encoder(tokenizer)
    assert fake.built == 1 and _rows(first(_utf8(_TEXTS))) == _hf_ids(tokenizer, _TEXTS)
    _swap_word_ids(tokenizer, "f", "g")
    second = tb.build_gigatoken_text_encoder(tokenizer)
    assert _rows(second(_utf8(_TEXTS))) == _hf_ids(tokenizer, _TEXTS)
    assert fake.built == 2


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda tokenizer: tokenizer.add_tokens(["c d"]), id="added-token"),
        pytest.param(
            lambda tokenizer: tokenizer.add_special_tokens({"additional_special_tokens": ["c"]}),
            id="vocabulary-word-made-special",
        ),
        pytest.param(
            lambda tokenizer: setattr(tokenizer, "_tokenizer", _tokenizer(tuple(reversed(_WORDS))).backend_tokenizer),
            id="backend-of-the-same-shape",
        ),
    ],
)
def test_a_tokenizer_changed_after_the_warm_up_gets_another_gigatoken_tokenizer(monkeypatch, change):
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    tb.warm_gigatoken_text_encoder(tokenizer)
    change(tokenizer)
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    assert fake.built == 2 and encoder is not None
    assert _rows(encoder(_utf8(_TEXTS))) == _hf_ids(tokenizer, _TEXTS)


def test_a_refused_build_drops_the_gigatoken_tokenizer_built_ahead(monkeypatch):
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    tb.warm_gigatoken_text_encoder(tokenizer)
    tokenizer.split_special_tokens = True
    assert tb.build_gigatoken_text_encoder(tokenizer) is None
    tokenizer.split_special_tokens = False
    _swap_word_ids(tokenizer, "f", "g")
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    assert _rows(encoder(_utf8(_TEXTS))) == _hf_ids(tokenizer, _TEXTS)


@pytest.mark.parametrize(
    "equality",
    [
        pytest.param({"__hash__": None}, id="unhashable"),
        pytest.param(
            {"__eq__": lambda self, other: np.array([True, False]), "__hash__": object.__hash__}, id="array-equality"
        ),
    ],
)
def test_a_tokenizer_with_its_own_equality_is_not_warmed_and_still_gets_a_text_encoder(monkeypatch, equality):
    """Remote code may define them, and a weak dictionary keyed by the tokenizer would call them. Another tokenizer's
    warm-up keeps the dictionary from being empty, where a lookup returns before it hashes the key."""
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    warmed = _tokenizer()
    tb.warm_gigatoken_text_encoder(warmed)
    tokenizer = _tokenizer()
    tokenizer.__class__ = type("_OwnEquality", (type(tokenizer),), equality)
    tb.warm_gigatoken_text_encoder(tokenizer)
    assert fake.built == 1, "the warm-up built for a tokenizer with its own equality"
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    assert encoder is not None and _rows(encoder(_utf8(_TEXTS))) == _hf_ids(tokenizer, _TEXTS)


def _time_out(*args):
    raise TimeoutError("the caller's deadline passed")


class _TimedOutComponent:
    def __getstate__(self):
        _time_out()


@pytest.mark.parametrize("step", ["warm_gigatoken_text_encoder", "build_gigatoken_text_encoder"])
def test_a_callers_oserror_while_gigatoken_builds_is_raised(monkeypatch, step):
    """A deadline's handler may raise one while gigatoken builds, where the warm-up leaves gigatoken's own errors to
    the build and the build turns them into a refusal: the caller's deadline must still end the bake."""
    fake = _FakeGigatoken()
    fake.Tokenizer = _time_out
    monkeypatch.setattr(tb, "gigatoken", fake)
    with pytest.raises(TimeoutError):
        getattr(tb, step)(_tokenizer())


def test_a_callers_oserror_while_the_encoding_state_is_read_is_raised():
    """The state reads only tokenizers' refusal of a custom component as no state."""
    backend = types.SimpleNamespace(normalizer=_TimedOutComponent(), pre_tokenizer=None)
    with pytest.raises(TimeoutError):
        tb._encoding_state(types.SimpleNamespace(backend_tokenizer=backend))


def test_the_warm_up_leaves_what_gigatoken_raises_to_the_build(monkeypatch, caplog):
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken(refuse=True))
    tokenizer = _tokenizer()
    tb.warm_gigatoken_text_encoder(tokenizer)
    with caplog.at_level("INFO", logger=tb.__name__):
        assert tb.build_gigatoken_text_encoder(tokenizer) is None
    assert "gigatoken cannot read it" in caplog.text


def test_no_warm_up_for_a_setting_gigatoken_does_not_follow(monkeypatch):
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    tokenizer.split_special_tokens = True
    tb.warm_gigatoken_text_encoder(tokenizer)
    assert fake.built == 0


@pytest.mark.parametrize(
    ("append_eos", "truncate"), [(True, True), (True, False), (False, True)], ids=["eos-capped", "eos-uncut", "no-eos"]
)
def test_the_text_map_encodes_through_a_verified_gigatoken(monkeypatch, caplog, append_eos, truncate):
    """The rows built from gigatoken's flat ids are the tokenizer's, capped at max_length with the EOS slot reserved."""
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    with caplog.at_level("INFO", logger="halo.data.pipeline.text_rows"):
        process = build_text_batch_processor(tokenizer, max_length=4, append_eos=append_eos, truncate=truncate)
    fake.encoded.clear()
    out = process(pa.table({"text": [*_TEXTS, "", None]}))
    assert fake.encoded == _TEXTS
    eos = [tokenizer.eos_token_id] if append_eos else []
    expected = [(ids[: 4 - len(eos)] if truncate else ids) + eos for ids in _hf_ids(tokenizer, _TEXTS)]
    assert any(len(ids) > 4 for ids in _hf_ids(tokenizer, _TEXTS))
    assert out.to_pydict() == {"input_ids": expected, "attention_mask": [[1] * len(ids) for ids in expected]}
    assert out.schema.types == [pa.list_(pa.int32()), pa.list_(pa.int8())]
    assert "encodes each batch by gigatoken" in caplog.text


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda tokenizer: tokenizer.add_tokens(["c d"]), id="added-token"),
        pytest.param(lambda tokenizer: setattr(tokenizer, "split_special_tokens", True), id="split-specials"),
        pytest.param(
            lambda tokenizer: tokenizer.add_special_tokens({"additional_special_tokens": ["c"]}),
            id="vocabulary-word-made-special",
        ),
        pytest.param(
            lambda tokenizer: _set_backend(tokenizer, "normalizer", normalizers.Lowercase()), id="normalizer"
        ),
        pytest.param(
            lambda tokenizer: _set_backend(tokenizer, "pre_tokenizer", pre_tokenizers.Whitespace()),
            id="pre-tokenizer",
        ),
        pytest.param(
            lambda tokenizer: _set_backend(tokenizer, "normalizer", normalizers.Normalizer.custom(_Lowercase())),
            id="custom-normalizer",
        ),
        pytest.param(
            lambda tokenizer: setattr(tokenizer, "_tokenizer", _tokenizer(tuple(reversed(_WORDS))).backend_tokenizer),
            id="backend-of-the-same-shape",
        ),
    ],
)
def test_a_tokenizer_changed_after_the_processor_was_built_leaves_gigatoken(monkeypatch, change):
    """gigatoken reads the tokenizer once, at build: a later change to what decides its ids (a vocabulary word made
    special keeps the tokenizer's length) would not reach it, so the batch takes the HF encode."""
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    process = build_text_batch_processor(tokenizer, max_length=64, append_eos=False, truncate=False)
    change(tokenizer)
    fake.encoded.clear()
    out = process(pa.table({"text": _TEXTS}))
    assert fake.encoded == []
    assert out.column("input_ids").to_pylist() == _hf_ids(tokenizer, _TEXTS)
    assert _hf_ids(tokenizer, _TEXTS) != [
        fake.Tokenizer(_tokenizer()).encode(text.encode()).tolist() for text in _TEXTS
    ]


def test_the_text_map_reads_a_large_string_column_in_chunks_through_gigatoken(monkeypatch):
    """A big split's text column can be large_string and come in several chunks, and any other column reads as its
    Python values, as on the tokenizer's path: gigatoken gets every text in order, and a null, an empty text or a value
    that is not text writes no row."""
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    process = build_text_batch_processor(tokenizer, max_length=64, append_eos=False, truncate=False)
    for column in (
        pa.chunked_array([[*_TEXTS[:3], None], ["", *_TEXTS[3:]]], pa.large_string()),
        pa.array([*_TEXTS[:3], None, "", *_TEXTS[3:]]).dictionary_encode(),
    ):
        fake.encoded.clear()
        out = process(pa.table({"text": column}))
        assert fake.encoded == _TEXTS
        assert out.column("input_ids").to_pylist() == _hf_ids(tokenizer, _TEXTS)
    assert process(pa.table({"text": [1, 2]})).num_rows == 0


def test_the_text_map_refuses_a_text_that_is_not_utf8(monkeypatch):
    """Arrow reads a Parquet string column without checking its bytes, and gigatoken would encode them as they
    stand."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    process = build_text_batch_processor(_tokenizer(), max_length=64, append_eos=False, truncate=False)
    with pytest.raises(ValueError, match="not valid UTF-8"):
        process(pa.table({"text": pa.array([b"a b", b"c \xff d"], pa.binary()).view(pa.string())}))


def test_the_text_bake_takes_the_gigatoken_tokenizer_built_ahead_of_it(monkeypatch):
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()
    config = PreprocessingConfig(
        model_name_or_path=MODEL_NAME, max_length=64, mode="text", append_eos=False, num_proc=1
    )
    warm_tokenization(tokenizer, config)
    assert fake.built == 1
    tokenized = tokenize_dataset(Dataset.from_dict({"text": _TEXTS}), tokenizer, config)
    assert fake.built == 1, "the text map built a gigatoken tokenizer of its own"
    assert tokenized["input_ids"] == _hf_ids(tokenizer, _TEXTS)


def test_no_warm_up_for_a_text_map_encoding_through_the_tokenizer_s_own_call(monkeypatch):
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    tokenizer = _tokenizer()

    class _OwnCall(type(tokenizer)):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    tokenizer.__class__ = _OwnCall
    warm_text_batch_processor(tokenizer)
    assert fake.built == 0


@pytest.mark.parametrize(
    ("mode", "backend", "built"),
    [("text", "hf", 1), ("chat", "hf", 0), ("text", "gigatoken", 0)],
    ids=["text-map", "chat-map", "gigatoken-backend"],
)
def test_the_tokenization_warm_up_builds_only_what_the_text_map_takes(monkeypatch, mode, backend, built):
    """Under the gigatoken backend the text map encodes through that backend's proxy, not the text encoder."""
    fake = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", fake)
    config = PreprocessingConfig(model_name_or_path=MODEL_NAME, max_length=64, mode=mode, tokenizer_backend=backend)
    warm_tokenization(_tokenizer(), config)
    assert fake.built == built


def test_the_real_text_encoder_matches_the_tokenizer():
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(INKLING_SMALL)
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    assert encoder is not None
    # gigatoken alone splits the last two otherwise: Unicode 17.0 letters and digits.
    texts = [
        *tb._PROBE_TEXTS,
        tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False),
        "plain 🚀 text",
        "\u088f's",
        "\U00011de01234",
    ]
    assert _rows(encoder(_utf8(texts))) == _hf_ids(tokenizer, texts)
    assert _rows(pickle.loads(pickle.dumps(encoder))(_utf8(texts))) == _hf_ids(tokenizer, texts)
    # A batch whose every text takes the tokenizer leaves gigatoken an empty one.
    assert _rows(encoder(_utf8(texts[-2:]))) == _hf_ids(tokenizer, texts[-2:])


def test_the_real_text_encoder_never_imports_awkward():
    """gigatoken's batch encode returns an awkward array, whose import costs a bake more CPU than batching saves: the
    probes and the encode return numpy arrays, so a fresh process never loads awkward."""
    pytest.importorskip("gigatoken")
    # Skip in this process when the tokenizer is not cached: in the probe, a skip only ends the process with status 1.
    load_cached_tokenizer(INKLING_SMALL)
    probe = (
        "import sys\n"
        "from halo.model_loading import tokenizer_backend as tb\n"
        "from tests.common.models import INKLING_SMALL\n"
        "from tests.common.tokenizers import load_cached_tokenizer\n"
        "encoder = tb.build_gigatoken_text_encoder(load_cached_tokenizer(INKLING_SMALL))\n"
        "assert encoder is not None and encoder([b'plain text', b'more text'])[0].size == 2\n"
        "assert 'awkward' not in sys.modules, 'awkward was imported'\n"
    )
    run = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-2000:]


def test_the_real_warm_up_keeps_no_tokenizer_alive():
    """gigatoken's tokenizer holds no reference to the tokenizer it was built from: the weak dictionary lets it go."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(INKLING_SMALL)
    tb.warm_gigatoken_text_encoder(tokenizer)
    assert tokenizer in tb._warmed_gigatoken_tokenizers
    dropped = weakref.ref(tokenizer)
    del tokenizer
    gc.collect()
    assert dropped() is None


def test_a_real_gemma4_tokenizer_gets_a_text_encoder():
    """Gemma 4 splits on the space its normalizer has turned into U+2581, a Split that never matches."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B)
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    assert encoder is not None
    texts = [*tb._PROBE_TEXTS, "two  spaces, a tab\tand\na newline", " lead and trail ", "\u2581 and \u2581\u2581x"]
    assert _rows(encoder(_utf8(texts))) == _hf_ids(tokenizer, texts)


def test_a_real_nfc_tokenizer_sends_a_text_not_in_nfc_to_the_tokenizer():
    """Qwen3 normalizes to NFC, which the tokenizers library and gigatoken reorder apart around U+0C3C, a mark of
    Unicode 14.0, after U+0301: that text is encoded by the tokenizer, and gigatoken gives the ids of texts in NFC, one
    holding the same mark. A text in NFC holding a code point newer than Python's Unicode database still takes the
    tokenizer."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    encoder = tb.build_gigatoken_text_encoder(tokenizer)
    assert encoder is not None
    reordered = "x\u0301\u0c3c"
    texts = [*tb._PROBE_TEXTS, reordered, "\u00e1\u0c3c", "e\u0301 or \u00e9", "\u088f's"]
    assert _rows(encoder(_utf8(texts))) == _hf_ids(tokenizer, texts)
    assert tb.gigatoken.Tokenizer(tokenizer).encode(reordered.encode()).tolist() != _hf_ids(tokenizer, [reordered])[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
