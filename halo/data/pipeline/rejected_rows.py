"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape; a non-text part stays content-bearing, so is refused."""
    if not isinstance(content, list):
        return ""
    if any(part.get("type") != "text" for part in content):
        raise ValueError(f"Only text content can be blanked, got parts of type {[p.get('type') for p in content]}.")
    return [{**part, "text": ""} for part in content]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row: dict[str, Any], filter_field: str = "input_ids") -> bool:
    """A content-bearing ``filter_field`` and an ``attention_mask``, where present, that is not all zero."""
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def _holds_nonzero(lists: pa.Array) -> np.ndarray:
    """Per row of a list array, whether it holds a non-zero value; a null row counts as holding one, as a missing
    mask does in :func:`is_valid_example`."""
    offsets = lists.offsets.to_numpy()
    start = offsets[0]
    values = lists.values.slice(start, offsets[-1] - start)
    nonzero = pc.fill_null(pc.not_equal(values, pa.scalar(0, values.type)), False).to_numpy(zero_copy_only=False)
    counts = np.concatenate(([0], np.cumsum(nonzero)))
    held = counts[offsets[1:] - start] > counts[offsets[:-1] - start]
    return held | lists.is_null().to_numpy(zero_copy_only=False)


def valid_token_row_mask(
    input_ids: pa.Array | pa.ChunkedArray, attention_mask: pa.Array | pa.ChunkedArray | None = None
) -> np.ndarray:
    """:func:`is_valid_example` over a batch of token-id list columns at once, read off their Arrow buffers instead of
    one Python row each: ids that are not null or empty, and a mask, where given, holding a non-zero."""
    keep = pc.fill_null(pc.list_value_length(input_ids), 0).to_numpy() > 0
    if attention_mask is not None:
        chunks = attention_mask.chunks if isinstance(attention_mask, pa.ChunkedArray) else [attention_mask]
        keep &= np.concatenate([_holds_nonzero(chunk) for chunk in chunks] or [np.ones(0, bool)])
    return keep


def _is_integer_list(field_type: pa.DataType) -> bool:
    return (pa.types.is_list(field_type) or pa.types.is_large_list(field_type)) and pa.types.is_integer(
        field_type.value_type
    )


def find_token_mask_columns(split: Dataset, filter_field: str) -> tuple[str, ...] | None:
    """The columns :func:`valid_token_row_mask` reads in ``split``, or None where :func:`is_valid_example` must judge
    it row by row: a column that is not token ids, or rows it would see as arrays or through a transform rather than
    Python lists."""
    schema = split.features.arrow_schema
    if split.format["type"] not in (None, "python"):
        return None
    if filter_field not in schema.names or not _is_integer_list(schema.field(filter_field).type):
        return None
    if "attention_mask" not in schema.names:
        return (filter_field,)
    return (filter_field, "attention_mask") if _is_integer_list(schema.field("attention_mask").type) else None


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
