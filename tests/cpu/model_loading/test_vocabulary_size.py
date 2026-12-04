#!/usr/bin/env python
"""``resolve_vocabulary_size`` counts what ``len()`` counts, for each tokenizer model, with added tokens the model
holds and ones it does not."""

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.model_loading.tokenizer_setup import resolve_vocabulary_size
from tests.common.models import INKLING_SMALL, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

_VOCAB = {"<unk>": 0, "a": 1, "b": 2, "ab": 3}
_MODELS = {
    "bpe": lambda: models.BPE(dict(_VOCAB), [("a", "b")], unk_token="<unk>"),
    "word-level": lambda: models.WordLevel(dict(_VOCAB), unk_token="<unk>"),
    "word-piece": lambda: models.WordPiece(dict(_VOCAB), unk_token="<unk>"),
    "unigram": lambda: models.Unigram([(token, -1.0) for token in _VOCAB], unk_id=0, byte_fallback=False),
}


class _OwnLength(PreTrainedTokenizerFast):
    def __len__(self) -> int:
        return 7


def _fast(model, tokenizer_class=PreTrainedTokenizerFast) -> PreTrainedTokenizerFast:
    backend = Tokenizer(model)
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer_class(tokenizer_object=backend, unk_token="<unk>")


@pytest.mark.parametrize("model", list(_MODELS))
def test_the_vocabulary_size_counts_what_len_counts(model):
    tokenizer = _fast(_MODELS[model]())
    assert resolve_vocabulary_size(tokenizer) == len(tokenizer) == len(_VOCAB)
    tokenizer.add_tokens(["a", "<new>"])  # one the model holds, one it does not
    tokenizer.add_special_tokens({"additional_special_tokens": ["<s1>", "b"]})
    assert resolve_vocabulary_size(tokenizer) == len(tokenizer) == len(_VOCAB) + 2


def test_a_unigram_model_holding_a_piece_twice_keeps_len():
    """Its own count is that of its piece list, one more than the distinct pieces ``len()`` counts."""
    tokenizer = _fast(models.Unigram([("<unk>", 0.0), ("a", -1.0), ("a", -2.0)], unk_id=0, byte_fallback=False))
    assert resolve_vocabulary_size(tokenizer) == len(tokenizer) == 2


def test_a_tokenizer_with_a_len_of_its_own_keeps_it():
    assert resolve_vocabulary_size(_fast(models.WordLevel(dict(_VOCAB), unk_token="<unk>"), _OwnLength)) == 7


@pytest.mark.parametrize("name", [QWEN3_0_6B, INKLING_SMALL])
def test_a_release_tokenizer_counts_what_len_counts(name):
    tokenizer = load_cached_tokenizer(name)
    assert resolve_vocabulary_size(tokenizer) == len(tokenizer)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
