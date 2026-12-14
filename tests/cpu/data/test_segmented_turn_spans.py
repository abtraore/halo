"""Segmented assistant turns, adapted from White Circle Halo's dbfe106a tests for the Inkling backport."""

import pytest

from halo.data.collators.packing import DataCollatorForCompletionOnlyLMWithPacking
from halo.data.completion_spans import (
    PACKED_SPAN_POLICY,
    PADDED_SPAN_POLICY,
    SELF_DISTILL_SPAN_POLICY,
    SpanBounds,
    find_segment_closer,
    resolve_completion_spans,
)
from tests.common.tiny_models import word_level_tokenizer

START, ASSISTANT, USER, TOOL, CLOSER, EOS = 9, 10, 11, 12, 7, 8
MARKER = [START, ASSISTANT]
BOUNDS = SpanBounds(turn_opener=START, segment_closer=CLOSER)
# A user turn, then one model turn in two segments: reasoning closed by the closer, the answer by the terminator.
TWO_SEGMENTS = [START, USER, 20, EOS, START, ASSISTANT, 30, 31, CLOSER, START, ASSISTANT, 40, EOS]


def _spans(sequence, bounds=BOUNDS, policy=PADDED_SPAN_POLICY, **kwargs):
    starts, ends = resolve_completion_spans(sequence, MARKER, frozenset({EOS}), span_bounds=bounds, **policy, **kwargs)
    return list(zip(starts, ends, strict=True))


@pytest.mark.parametrize("policy", [PADDED_SPAN_POLICY, PACKED_SPAN_POLICY], ids=["padded", "packed"])
def test_a_turn_written_in_segments_is_one_span(policy):
    assert _spans(TWO_SEGMENTS, policy=policy) == [(4, 12)]
    # Without the closer the reasoning segment has no terminator before the next marker and trains nothing.
    assert _spans(TWO_SEGMENTS, bounds=BOUNDS._replace(segment_closer=None), policy=policy) == [(4, -1), (9, 12)]


def test_every_segment_of_a_turn_joins_it():
    """Reasoning, then two tool calls: the closer ends all but the last."""
    sequence = [START, ASSISTANT, 30, CLOSER, START, ASSISTANT, 31, CLOSER, START, ASSISTANT, 32, EOS]
    assert _spans(sequence) == [(0, 11)]


def test_a_closer_before_another_roles_turn_ends_no_segment():
    """A segment followed by a tool's turn, not the model's, keeps today's no-op span."""
    sequence = [START, ASSISTANT, 30, CLOSER, START, TOOL, 50, EOS, START, ASSISTANT, 40, EOS]
    assert _spans(sequence) == [(0, -1), (8, 11)]


def test_a_one_token_marker_joins_its_segments_and_never_another_roles_message():
    """Where the marker is one token it is the turn opener too (Inkling's ``<|message_model|>``), so no opener bounds a
    span at another role's message, which the same token closes."""
    model, other = 13, 14
    bounds = SpanBounds(turn_opener=model, segment_closer=CLOSER)

    def spans(sequence, span_bounds=bounds):
        found = resolve_completion_spans(
            sequence, [model], frozenset({EOS}), span_bounds=span_bounds, **PADDED_SPAN_POLICY
        )
        return list(zip(*found, strict=True))

    assert spans([other, 20, CLOSER, model, 30, CLOSER, model, 40, CLOSER, EOS]) == [(3, 9)]
    # A model message no terminator ends, then a user message, then the next model message: it trains nothing, as
    # without the rule, and the user message stays untrained.
    interrupted = [other, 20, CLOSER, model, 30, CLOSER, other, 21, CLOSER, model, 40, CLOSER, EOS]
    assert spans(interrupted) == [(3, -1), (9, 12)]
    assert spans(interrupted, bounds._replace(segment_closer=None)) == [(3, -1), (9, 12)]
    # A user message whose text spells the marker: the quoted marker opens no message, so nothing after it trains.
    quoting = [other, 20, model, 21, CLOSER, model, 40, CLOSER, EOS]
    assert spans(quoting) == [(2, -1), (5, 8)]


@pytest.mark.parametrize("policy", [PADDED_SPAN_POLICY, PACKED_SPAN_POLICY], ids=["padded", "packed"])
def test_a_segment_joins_the_next_marker_only_where_the_closer_stands_right_before_it(policy):
    """A closer earlier in the segment, or none at all (an answer quoting the marker), joins nothing: the first span
    stays untrained and the second starts at the inner marker."""
    closer_earlier = [START, ASSISTANT, 30, CLOSER, 31, START, ASSISTANT, 40, EOS]
    assert _spans(closer_earlier, policy=policy) == [(0, -1), (5, 8)]
    quoting = [START, ASSISTANT, 30, START, ASSISTANT, 40, EOS]
    assert _spans(quoting, policy=policy) == [(0, -1), (3, 6)]


def test_a_cut_last_segment_leaves_the_turn_untrained():
    """The turn has no terminator, so its earlier segments do not train on their own; a packed row's end closes it."""
    sequence = [START, ASSISTANT, 30, CLOSER, START, ASSISTANT, 40]
    assert _spans(sequence) == [(0, -1)]
    assert _spans(sequence, policy=PACKED_SPAN_POLICY) == [(0, 6)]


def test_the_last_turn_trains_whole_under_last_assistant_only():
    sequence = [*TWO_SEGMENTS, START, USER, 21, EOS, START, ASSISTANT, 32, CLOSER, START, ASSISTANT, 41, EOS]
    assert _spans(sequence, train_on_last_assistant_only=True) == [(17, 24)]


def test_a_span_after_the_marker_takes_the_inner_marker():
    """The model writes the inner marker itself, so it trains where the first one does not."""
    policy = {**PADDED_SPAN_POLICY, "include_marker": False}
    assert _spans(TWO_SEGMENTS, policy=policy) == [(6, 12)]


def test_the_single_scan_already_runs_through_a_turns_markers():
    assert _spans(TWO_SEGMENTS, policy=SELF_DISTILL_SPAN_POLICY) == [(6, 12)]
    assert _spans(TWO_SEGMENTS, bounds=SpanBounds(turn_opener=START), policy=SELF_DISTILL_SPAN_POLICY) == [(6, 12)]


def test_packed_inkling_turn_trains_reasoning_and_answer_without_crossing_documents():
    tokenizer = word_level_tokenizer(["q", "t", "a"])
    marker = "<|message_model|>"
    closer = "<|end_message|>"
    tokenizer.add_tokens(["<|message_user|>", marker, closer, "<|content_model_end_sampling|>"], special_tokens=True)
    tokenizer.eos_token = "<|content_model_end_sampling|>"
    tokenizer.chat_template = (
        "{% for m in messages %}{% if m.role == 'user' %}<|message_user|>{{ m.content }}<|end_message|>"
        "{% else %}{% if m.reasoning_content %}<|message_model|>{{ m.reasoning_content }}<|end_message|>{% endif %}"
        "<|message_model|>{{ m.content }}<|end_message|>{{ eos_token }}{% endif %}{% endfor %}"
    )
    eos = frozenset({tokenizer.eos_token_id})
    collator = DataCollatorForCompletionOnlyLMWithPacking(marker, tokenizer=tokenizer, eos_token_ids=eos)
    assert collator.span_bounds.segment_closer == tokenizer.convert_tokens_to_ids(closer)
    conversation = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "t"}]
    text = tokenizer.apply_chat_template(conversation, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    assert len(ids) == 10
    labels = collator([{"input_ids": ids * 2, "seq_lengths": [len(ids), len(ids)]}])["labels"].flatten().tolist()
    assert labels == ([-100] * 3 + ids[3:]) * 2
    assert find_segment_closer(tokenizer, marker, eos | {tokenizer.convert_tokens_to_ids(closer)}) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
