"""Text row processors: the chat render and tokenization a coordinated map runs over a text corpus, per row or batch."""

import functools
import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.model_loading.tokenizer_backend import GigatokenTextEncoder, build_gigatoken_text_encoder
from halo.models.introspection.context_window import is_bounded_length
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _is_library_step(tokenizer: PreTrainedTokenizer, step: str) -> bool:
    """Whether ``step`` of a tokenizer's call is transformers' own: not set on the instance, nor overridden by a model
    class or remote code."""
    if step in vars(tokenizer):
        return False
    owner = next((cls for cls in tokenizer.__class__.__mro__ if step in vars(cls)), None)
    return owner is None or owner.__module__.startswith("transformers.tokenization_")


def text_row_costs(dataset: Dataset, text_field: str) -> np.ndarray:
    """Each row's share of :func:`build_text_batch_processor`'s work, for a balanced map: its text bytes, plus one for
    the row. Read off the Arrow column, through the dataset's indices where it has them."""
    lengths = pc.binary_length(dataset.data.column(text_field))
    if dataset._indices is not None:
        lengths = lengths.take(dataset._indices.column(0))
    return pc.fill_null(lengths, 0).to_numpy() + 1


def _encode(tokenizer: PreTrainedTokenizer, text: str | list[str]) -> list:
    """The ids of ``text``, a document or a batch of them, with no special tokens, truncation or attention mask."""
    return tokenizer(text, add_special_tokens=False, truncation=False, return_attention_mask=False)["input_ids"]


def _encode_in_backend(tokenizer: PreTrainedTokenizerFast, texts: list[str]) -> list[list[int]]:
    """:func:`_encode`'s ids for a batch, read straight off the Rust backend's encodings, readied as the tokenizer's own
    call readies it (no truncation or padding, its ``split_special_tokens``). Skips the Python dict the call builds
    around every encoding."""
    backend = tokenizer.backend_tokenizer
    if backend.truncation is not None:
        backend.no_truncation()
    if backend.padding is not None:
        backend.no_padding()
    if backend.encode_special_tokens != tokenizer.split_special_tokens:
        backend.encode_special_tokens = tokenizer.split_special_tokens
    return [encoding.ids for encoding in backend.encode_batch(texts, add_special_tokens=False)]


def _batch_encoding(tokenizer: PreTrainedTokenizer) -> str:
    """How the text map encodes a batch: ``document``, one call per text, where a step of the tokenizer's call is not
    the library's own and may treat a text and a batch apart (CodeLlama splits ``<FILL_ME>`` out of a single string
    only); ``backend``, straight through a library fast tokenizer's Rust backend, where every step the call takes
    around it is the library's own too; else ``call``, one call per batch. Read off the class and the instance, so
    every rank picks alike, and per batch, so a step set after the processor was built still counts."""
    if not all(_is_library_step(tokenizer, step) for step in ("__call__", "_encode_plus")):
        return "document"
    # type(), not isinstance(): a backend proxy such as gigatoken's reports the wrapped class.
    if issubclass(type(tokenizer), PreTrainedTokenizerFast) and all(
        _is_library_step(tokenizer, step)
        for step in (
            "_get_padding_truncation_strategies",
            "_switch_to_input_mode",
            "set_truncation_and_padding",
            "_convert_encoding",
        )
    ):
        return "backend"
    return "call"


def _process_text_batch(
    batch: dict[str, list],
    *,
    tokenizer: PreTrainedTokenizer,
    text_field: str,
    cap: int | None,
    eos: list[int],
    text_encoder: GigatokenTextEncoder | None,
) -> pa.Table:
    """:func:`build_text_batch_processor`'s batch map. gigatoken encodes where the batch would take the backend path
    and ``text_encoder`` was verified on this tokenizer as it stands."""
    column = batch.get(text_field)
    texts = [text for text in (column if column is not None else []) if isinstance(text, str) and text]
    encoding = _batch_encoding(tokenizer)
    if not texts:
        encoded = []
    elif encoding == "backend" and text_encoder is not None and text_encoder.is_built_for(tokenizer):
        encoded = text_encoder(texts)
    elif encoding == "backend":
        encoded = _encode_in_backend(tokenizer, texts)
    elif encoding == "call":
        encoded = _encode(tokenizer, texts)
    else:
        encoded = [_encode(tokenizer, text) for text in texts]
    # A text the tokenizer reads as nothing (whitespace, characters its normalizer strips) writes no row either.
    input_ids = [ids for ids in (ids[:cap] + eos for ids in encoded) if ids]
    offsets = np.zeros(len(input_ids) + 1, dtype=np.int32)
    np.cumsum([len(ids) for ids in input_ids], out=offsets[1:])
    return pa.table(
        {
            "input_ids": pa.array(input_ids, type=pa.list_(pa.int32())),
            "attention_mask": pa.ListArray.from_arrays(pa.array(offsets), pa.array(np.ones(offsets[-1], np.int8))),
        }
    )


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, list]], pa.Table]:
    """Batched map (``batched=True``) of raw-text (pretraining) documents to token rows: one row per document holding
    text, ending in an EOS so packing keeps boundaries. A batch is encoded as :func:`_batch_encoding` picks, the backend
    path through gigatoken where :func:`build_gigatoken_text_encoder` gives an encoder, and returns as an Arrow table at
    the widths datasets' writer gives these columns (int32 ids, an int8 all-ones mask built from the row lengths).
    ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split`` keeps it, ``bfd`` drops it)."""
    eos = [tokenizer.eos_token_id] if append_eos and tokenizer.eos_token_id is not None else []
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = max_length - len(eos) if truncate else None
    encoding = _batch_encoding(tokenizer)
    # Built here, once: forked map workers inherit it.
    text_encoder = build_gigatoken_text_encoder(tokenizer) if encoding == "backend" else None
    if is_global_main_process():
        how = "gigatoken" if text_encoder is not None else encoding
        logger.info(f"The text map encodes each batch by {how} ({type(tokenizer).__name__}).")
    # A partial, so the map's cache key reads every bound value.
    return functools.partial(
        _process_text_batch, tokenizer=tokenizer, text_field=text_field, cap=cap, eos=eos, text_encoder=text_encoder
    )
