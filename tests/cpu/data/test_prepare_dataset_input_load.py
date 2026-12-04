#!/usr/bin/env python
"""``run_dataset_preparation`` loads its input in a forked process while it loads the tokenizer and builds ahead the
longest part of the tokenization's setup, and the bake gets the dataset an in-process load gives, mapped from the same
Arrow files. The load's error raises in the tool with the load's traceback, and so do the death of its process and an
input file replaced before the tool reopens it. An error in the tool or a signal stops the load at once, which removes
its partial output, and no later stop cuts that removal short; a load that ignores SIGTERM is killed, a SIGINT the tool
ignores leaves the load running, and the tool's own death ends the load too. What the load prints is out before the tool
goes on, and neither the load's exit nor a thread it leaves running holds the tool, stopped or not. No tokenizer or
processor load counts the vocabulary: the bake counts it once, for its metadata, and its summary logs that count."""

import contextlib
import io
import json
import logging
import multiprocessing
import os
import signal
import struct
import sys
import threading
import time
import types

import pytest
from datasets import Dataset, DatasetDict
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from tests.common.tiny_models import word_level_tokenizer

# The test's own process: a load running here must not exit it.
_TOOL_PID = os.getpid()
# The identities the tool compares, before any test wraps them.
_FILE_IDENTITIES = prepare_dataset_tool._file_identities
# Longer than any test here waits, so a tool that waits for such a load fails its test.
_ENDLESS_LOAD_S = 120
# How long a test waits for a load to start or to stop.
_WAIT_S = 30
# How long the stub load takes to remove its partial output: long enough for a second stop to land meanwhile.
_CLEANUP_S = 0.3


def _appears(path: str) -> bool:
    """Whether ``path`` exists within ``_WAIT_S``."""
    deadline = time.monotonic() + _WAIT_S
    while not os.path.exists(path):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def _meet(directory: str, mine: str, theirs: str) -> bool:
    """Mark ``mine`` in ``directory``, then wait for ``theirs``: whether the other load ran meanwhile."""
    open(os.path.join(directory, mine), "w").close()
    return _appears(os.path.join(directory, theirs))


def _input_meeting_the_tokenizer(args):
    met = _meet(os.path.dirname(args.output), "input", "tokenizer")
    return DatasetDict({"train": Dataset.from_dict({"pid": [os.getpid()], "met": [met]})})


def _input_that_raises(args):
    raise ValueError(f"{args.input} has no 'train' split")


def _input_that_exits(args):
    sys.exit(f"{args.input} has no readable header")


def _input_whose_error_pickles_without_its_notes(args):
    raise json.JSONDecodeError(f"{args.input} has a malformed state.json", "{", 1)


class _KeywordOnlyError(Exception):
    """An error pickle cannot rebuild, as its constructor takes no positional argument."""

    def __init__(self, *, url: str):
        super().__init__(f"{url} answered 503")


def _input_raising_an_error_pickle_cannot_rebuild(args):
    raise _KeywordOnlyError(url=args.input)


class _Unpicklable:
    def __reduce__(self):
        raise TypeError("this dataset cannot be pickled")


def _input_that_cannot_cross(args):
    """A dataset pickle cannot write, so the load's send fails."""
    dataset = DatasetDict({"train": Dataset.from_dict({"text": ["doc"]})})
    dataset.attachment = _Unpicklable()
    return dataset


class _ErrorStoppingTheLoadOnceFormatted(Exception):
    """An error whose text, formatted in the load's process, stops that process. traceback formats an error's text
    inside a bare except, which swallows the stop raised there."""

    def __str__(self):
        if os.getpid() != _TOOL_PID:
            os.kill(os.getpid(), signal.SIGTERM)
        return "formatted"


def _input_raising_an_error_stopping_the_load(args):
    raise _ErrorStoppingTheLoadOnceFormatted


class _UnpicklableStoppingTheLoad:
    def __reduce__(self):
        raise _ErrorStoppingTheLoadOnceFormatted


def _input_that_cannot_cross_and_stops_the_load(args):
    dataset = _input_that_cannot_cross(args)
    dataset.attachment = _UnpicklableStoppingTheLoad()
    return dataset


def _input_whose_process_dies(args):
    if os.getpid() == _TOOL_PID:
        raise AssertionError("the input loaded in the tool's own process")
    os._exit(1)


def _send_part_of_a_message(args, sender, tool_pid):
    """A load that dies partway through its message: the length of a whole one, then a few of its bytes."""
    os.write(sender.fileno(), struct.pack("!i", 1 << 20) + b"part of a pickle")
    os._exit(3)


def _record_the_load(args) -> None:
    """Record this process's pid beside the output, for :func:`_started_load`."""
    path = os.path.join(os.path.dirname(args.output), "load.pid")
    with open(f"{path}.partial", "w") as fh:
        fh.write(str(os.getpid()))
    os.replace(f"{path}.partial", path)


def _input_leaving_a_thread_running(args):
    _record_the_load(args)
    threading.Thread(target=time.sleep, args=(_ENDLESS_LOAD_S,)).start()
    return DatasetDict({"train": Dataset.from_dict({"text": ["doc"]})})


def _input_that_prints(args):
    print("loading the input")
    return DatasetDict({"train": Dataset.from_dict({"text": ["doc"]})})


def _input_that_prints_once_started(args):
    _record_the_load(args)
    return _input_that_prints(args)


class _StdoutSlowToFlushInTheLoad(io.TextIOWrapper):
    """A buffered stdout, as under a pipe or a file, whose flush takes half a second in the load's process."""

    def flush(self):
        if os.getpid() != _TOOL_PID:
            time.sleep(0.5)
        super().flush()


class _StdoutNobodyDrainsInTheLoad(io.TextIOWrapper):
    """A buffered stdout whose flush in the load's process marks its start, then waits longer than any test, as one
    into a pipe nobody reads."""

    def flush(self):
        if os.getpid() != _TOOL_PID:
            open(f"{self.buffer.name}.flushing", "w").close()
            time.sleep(_ENDLESS_LOAD_S)
        super().flush()


def _endless_input(args):
    """Load for longer than any test waits, holding partial output that the load removes as it unwinds, as datasets
    removes its ``.incomplete`` Arrow folder, and marking the start of that cleanup."""
    directory = os.path.dirname(args.output)
    incomplete = os.path.join(directory, "input.incomplete")
    os.mkdir(incomplete)
    try:
        _record_the_load(args)
        time.sleep(_ENDLESS_LOAD_S)
    finally:
        open(os.path.join(directory, "cleaning"), "w").close()
        time.sleep(_CLEANUP_S)
        os.rmdir(incomplete)


def _input_running_a_thread_while_it_loads(args):
    """A non-daemon thread, then a load for longer than any test waits."""
    threading.Thread(target=time.sleep, args=(_ENDLESS_LOAD_S,)).start()
    _record_the_load(args)
    time.sleep(_ENDLESS_LOAD_S)


def _input_interrupted_with_its_process_group(args):
    """A load that gets the SIGINT a Ctrl-C sends the tool's whole process group, then finishes."""
    os.kill(os.getpid(), signal.SIGINT)
    return DatasetDict({"train": Dataset.from_dict({"text": ["doc"]})})


def _input_ignoring_sigterm(args):
    """A load deaf to SIGTERM, as one stuck in native code is."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    _record_the_load(args)
    time.sleep(_ENDLESS_LOAD_S)


def _send_then_linger(args, sender, tool_pid):
    """A load that sends its dataset, then takes longer to exit than any test waits."""
    _record_the_load(args)
    sender.send(("loaded", DatasetDict({"train": Dataset.from_dict({"text": ["doc"]})}), {}))
    time.sleep(_ENDLESS_LOAD_S)


@contextlib.contextmanager
def _disposition(signum: int, handler):
    """``handler`` for ``signum`` in the tool's process, inherited by its forked load, whatever pytest started with."""
    previous = signal.signal(signum, handler)
    try:
        yield
    finally:
        signal.signal(signum, previous)


def _started_load(directory) -> int:
    """The pid of the endless load once it has started."""
    path = os.path.join(directory, "load.pid")
    assert _appears(path), "the input load never started"
    with open(path) as fh:
        return int(fh.read())


def _is_running(pid: int) -> bool:
    """Whether ``pid`` runs: a process that has exited lingers as a zombie until its parent reaps it."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rpartition(")")[2].split()[0] not in ("Z", "X")
    except FileNotFoundError:
        return False


def _ends(pid: int) -> bool:
    """Whether ``pid`` stops running within ``_WAIT_S``."""
    deadline = time.monotonic() + _WAIT_S
    while _is_running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


def _stub_the_tool(tmp_path, monkeypatch, *, source: str = "in", test_size: float | None = None, load_tokenizer=None):
    """The tool's arguments and config for a local output, with the bake itself stubbed, and the dict that receives
    the dataset and tokenizer the bake is handed."""
    handed = {}

    def _preprocess(*, dataset, tokenizer_or_processor, config, output_dir):
        handed.update(dataset=dataset, tokenizer=tokenizer_or_processor)
        os.makedirs(output_dir)
        return {
            "metadata": types.SimpleNamespace(
                total_train_examples=1, total_test_examples=0, num_shards=1, packed=False, tokenizer_vocab_size=1
            )
        }

    args = types.SimpleNamespace(
        input=source,
        output=str(tmp_path / "out"),
        test_size=test_size,
        overwrite=False,
        dry_run=False,
        private=False,
        allow_cross_document_linear_attention=False,
    )
    config = types.SimpleNamespace(
        pack_sequences=False,
        is_vlm=False,
        model_name_or_path="model",
        max_length=8,
        num_shards=1,
        mode="chat",
        tokenizer_backend="hf",
    )
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets_cache"))
    monkeypatch.setattr(prepare_dataset_tool, "PartialState", lambda: types.SimpleNamespace(num_processes=1))
    monkeypatch.setattr(prepare_dataset_tool, "load_tokenizer", load_tokenizer or (lambda config: "tokenizer"))
    monkeypatch.setattr(prepare_dataset_tool, "require_declared_columns", lambda *a: None)
    monkeypatch.setattr(prepare_dataset_tool, "preprocess_dataset", _preprocess)
    return args, config, handed


def _bake(tmp_path, monkeypatch, **stubs) -> dict:
    """Run the tool with :func:`_stub_the_tool`'s stubs; the dataset and tokenizer the bake was handed."""
    args, config, handed = _stub_the_tool(tmp_path, monkeypatch, **stubs)
    prepare_dataset_tool.run_dataset_preparation(args, config)
    return handed


def test_the_input_loads_in_another_process_while_the_tokenizer_loads(tmp_path, monkeypatch):
    """Each load waits for the other to start, so loading them one after the other fails one of the waits."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_meeting_the_tokenizer)
    handed = _bake(tmp_path, monkeypatch, load_tokenizer=lambda config: _meet(str(tmp_path), "tokenizer", "input"))
    row = handed["dataset"]["train"][0]
    assert handed["tokenizer"] and row["met"], "the two loads did not overlap"
    assert row["pid"] != os.getpid()


def test_the_tokenization_setup_is_built_ahead_while_the_input_loads(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_meeting_the_tokenizer)
    warmed = []
    monkeypatch.setattr(
        prepare_dataset_tool,
        "warm_tokenization",
        lambda tokenizer, config: warmed.append((tokenizer, _meet(str(tmp_path), "tokenizer", "input"))),
    )
    handed = _bake(tmp_path, monkeypatch)
    assert warmed == [("tokenizer", True)] and handed["dataset"]["train"][0]["met"], "the setup waited for the input"


def test_the_bake_counts_the_vocabulary_once_after_the_tokenizer_load(tmp_path, monkeypatch, caplog):
    """Counting a fast tokenizer's vocabulary builds all of it, about 0.04 s on Inkling 2's: neither the tokenizer
    load nor a VLM processor's load counts it, the metadata does, and the summary logs that count."""
    model = str(tmp_path / "model")
    word_level_tokenizer(("doc", "one", "two")).save_pretrained(model)
    counts = []
    count = PreTrainedTokenizerFast.__len__

    def counting(tokenizer):
        counts.append(count(tokenizer))
        return counts[-1]

    monkeypatch.setattr(PreTrainedTokenizerFast, "__len__", counting)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets_cache"))
    processor = types.SimpleNamespace(tokenizer=word_level_tokenizer(("doc", "one", "two")))
    monkeypatch.setattr(prepare_dataset_tool.AutoProcessor, "from_pretrained", lambda *_args, **_kwargs: processor)
    prepare_dataset_tool._load_tokenizer_or_processor(PreprocessingConfig(model_name_or_path=model, is_vlm=True))
    config = PreprocessingConfig(model_name_or_path=model, max_length=8, mode="text", num_proc=1)
    tokenizer = prepare_dataset_tool._load_tokenizer_or_processor(config)
    assert counts == [], "a tokenizer or processor load counted the vocabulary"
    dataset = DatasetDict({"train": Dataset.from_dict({"text": ["doc one", "two doc"]})})
    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        prepare_dataset_tool.bake(dataset, tokenizer, config, str(tmp_path / "out"), str(tmp_path / "scratch"))
    assert counts == [5], f"the bake counted the vocabulary {len(counts)} times"
    assert "Tokenizer vocab size: 5" in caplog.text


def test_the_bake_gets_the_dataset_an_in_process_load_gives(tmp_path, monkeypatch):
    raw = str(tmp_path / "raw")
    Dataset.from_dict({"text": [f"doc {i}" for i in range(8)]}).save_to_disk(raw)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "datasets_cache"))
    expected = prepare_dataset_tool.load_input_dataset(types.SimpleNamespace(input=raw, test_size=0.25))
    dataset = _bake(tmp_path, monkeypatch, source=raw, test_size=0.25)["dataset"]
    assert sorted(dataset) == sorted(expected) == ["test", "train"]
    for split in expected:
        assert dataset[split].cache_files, f"{split} came back as a copy of its rows"
        assert dataset[split].cache_files == expected[split].cache_files
        assert dataset[split]._fingerprint == expected[split]._fingerprint
        assert dataset[split].to_dict() == expected[split].to_dict()


@pytest.mark.parametrize(
    "load, error",
    [
        (_input_that_raises, ValueError),
        (_input_whose_error_pickles_without_its_notes, json.JSONDecodeError),
        (_input_that_exits, SystemExit),
    ],
    ids=["value-error", "decode-error", "its-own-exit"],
)
def test_a_load_that_raises_raises_in_the_tool_with_its_traceback(tmp_path, monkeypatch, load, error):
    """A JSONDecodeError pickles as its message, document and position alone, without the notes the load gave it, and
    the load's own exit ends the tool as it would in one process."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", load)
    with pytest.raises(error, match="^in has") as raised:
        _bake(tmp_path, monkeypatch)
    assert any(load.__name__ in note for note in raised.value.__notes__)


def test_an_error_pickle_cannot_rebuild_raises_with_its_traceback(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_raising_an_error_pickle_cannot_rebuild)
    with pytest.raises(RuntimeError, match=r"(?s)cannot cross processes.*_KeywordOnlyError: in answered 503"):
        _bake(tmp_path, monkeypatch)


def test_a_load_whose_process_dies_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_whose_process_dies)
    with pytest.raises(RuntimeError, match="exited with code 1 before it sent the dataset"):
        _bake(tmp_path, monkeypatch)


def test_a_load_whose_dataset_cannot_cross_prints_why(tmp_path, monkeypatch):
    """The tool's error points at what the load printed, here through a stderr that holds its text until a flush, as a
    capture does."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_that_cannot_cross)
    with io.TextIOWrapper(open(tmp_path / "stderr", "wb")) as stderr, monkeypatch.context() as patch:
        patch.setattr(sys, "stderr", stderr)
        with pytest.raises(RuntimeError, match="exited with code 1 "):
            _bake(tmp_path, monkeypatch)
    assert "this dataset cannot be pickled" in (tmp_path / "stderr").read_text()


class _StdoutBrokenInTheLoad(io.StringIO):
    """A stdout whose reader is gone in the load's process."""

    def flush(self):
        if os.getpid() != _TOOL_PID:
            raise BrokenPipeError(32, "Broken pipe")


def test_a_load_whose_stdout_is_broken_prints_why_on_stderr(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_that_prints)
    with io.TextIOWrapper(open(tmp_path / "stderr", "wb")) as stderr, monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", _StdoutBrokenInTheLoad())
        patch.setattr(sys, "stderr", stderr)
        with pytest.raises(RuntimeError, match="exited with code 1 "):
            _bake(tmp_path, monkeypatch)
    assert "BrokenPipeError" in (tmp_path / "stderr").read_text()


class _StderrStoppingTheLoadAtATraceback(io.StringIO):
    """A stderr that stops the load's process as it starts to print a traceback."""

    def write(self, text):
        if os.getpid() != _TOOL_PID and text.startswith("Traceback"):
            os.kill(os.getpid(), signal.SIGTERM)
        return super().write(text)


def test_a_stop_while_the_load_reports_a_failed_send_exits_with_the_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_that_cannot_cross)
    monkeypatch.setattr(sys, "stderr", _StderrStoppingTheLoadAtATraceback())
    with pytest.raises(RuntimeError, match=f"exited with code {128 + signal.SIGTERM} "):
        _bake(tmp_path, monkeypatch)


class _StderrNobodyDrainsInTheLoad(io.StringIO):
    """A stderr whose writes in the load's process wait longer than any test, as into a full pipe nobody reads."""

    def write(self, text):
        if os.getpid() != _TOOL_PID:
            time.sleep(_ENDLESS_LOAD_S)
        return super().write(text)


@pytest.mark.parametrize(
    "load",
    [_input_raising_an_error_stopping_the_load, _input_that_cannot_cross_and_stops_the_load],
    ids=["load-error", "send-error"],
)
def test_a_stop_swallowed_by_a_bare_except_still_ends_the_load(tmp_path, monkeypatch, load):
    """The stop lands while traceback formats the error, so only the load's own record of it keeps the load from
    sending its error, or from printing a report that would wait for ever."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", load)
    monkeypatch.setattr(sys, "stderr", _StderrNobodyDrainsInTheLoad())
    began = time.monotonic()
    with pytest.raises(RuntimeError, match=f"exited with code {128 + signal.SIGTERM} "):
        _bake(tmp_path, monkeypatch)
    assert time.monotonic() - began < _WAIT_S, "the stopped load waited on its output"


def test_a_tool_started_without_stdout_gets_its_dataset(tmp_path, monkeypatch):
    """Python sets sys.stdout to None when it starts without file descriptor 1."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_that_prints)
    monkeypatch.setattr(sys, "stdout", None)
    handed = _bake(tmp_path, monkeypatch)
    assert handed["dataset"]["train"]["text"] == ["doc"]


def test_a_load_that_dies_partway_through_its_message_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "_send_input_dataset", _send_part_of_a_message)
    with pytest.raises(RuntimeError, match="exited with code 3 before it sent the dataset"):
        _bake(tmp_path, monkeypatch)


def test_a_thread_the_load_leaves_running_does_not_hold_its_process(tmp_path, monkeypatch):
    """The tool's exit waits for the load's process, as multiprocessing joins every child at exit."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_leaving_a_thread_running)
    handed = _bake(tmp_path, monkeypatch)
    assert handed["dataset"]["train"]["text"] == ["doc"]
    assert _ends(_started_load(tmp_path)), "the load's process waited for a thread it left running"


def test_an_input_file_replaced_before_the_tool_reopens_it_raises(tmp_path, monkeypatch):
    """The tool reopens the Arrow files the load mapped by their paths, so a file replaced meanwhile would bake rows
    the load never saw under the loaded dataset's fingerprint."""
    raw, other = str(tmp_path / "raw"), str(tmp_path / "other")
    Dataset.from_dict({"text": ["loaded"]}).save_to_disk(raw)
    Dataset.from_dict({"text": ["replaced"]}).save_to_disk(other)

    def identities_then_mark(dataset):
        identities = _FILE_IDENTITIES(dataset)
        open(tmp_path / "loaded", "w").close()  # the load's own record taken, the tokenizer may replace the file
        return identities

    monkeypatch.setattr(prepare_dataset_tool, "_file_identities", identities_then_mark)

    def tokenizer_replacing_the_input(config):
        assert _appears(str(tmp_path / "loaded")), "the input never loaded"
        shard = "data-00000-of-00001.arrow"
        os.replace(os.path.join(other, shard), os.path.join(raw, shard))
        return "tokenizer"

    with pytest.raises(RuntimeError, match="changed on disk"):
        _bake(tmp_path, monkeypatch, source=raw, load_tokenizer=tokenizer_replacing_the_input)


def test_what_the_load_prints_is_out_before_the_tool_goes_on(tmp_path, monkeypatch):
    """The load's flush is slow, so a load that flushes after it sends its result leaves its line out of the file when
    the tool reads it, and a load that never flushes loses it."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_that_prints)
    with _StdoutSlowToFlushInTheLoad(open(tmp_path / "stdout", "wb")) as stdout, monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", stdout)
        _bake(tmp_path, monkeypatch)
        assert "loading the input" in (tmp_path / "stdout").read_text()


def test_a_load_stopped_while_its_output_does_not_drain_exits_at_once(tmp_path, monkeypatch):
    """The stop lands in the flush before the send, and a second flush on the way out would wait for ever."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_that_prints_once_started)

    def tokenizer_stopping_the_flushing_load(config):
        load = _started_load(tmp_path)
        assert _appears(str(tmp_path / "stdout.flushing")), "the load never flushed its output"
        os.kill(load, signal.SIGTERM)
        return "tokenizer"

    began = time.monotonic()
    with _StdoutNobodyDrainsInTheLoad(open(tmp_path / "stdout", "wb")) as stdout, monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", stdout)
        with pytest.raises(RuntimeError, match=f"exited with code {128 + signal.SIGTERM} "):
            _bake(tmp_path, monkeypatch, load_tokenizer=tokenizer_stopping_the_flushing_load)
    assert time.monotonic() - began < _WAIT_S, "the stopped load waited on its output"


def test_the_tool_goes_on_without_waiting_for_the_load_to_exit(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "_send_input_dataset", _send_then_linger)
    began = time.monotonic()
    try:
        handed = _bake(tmp_path, monkeypatch)
        assert time.monotonic() - began < _WAIT_S, "the tool waited for the load's process to exit"
    finally:
        os.kill(_started_load(tmp_path), signal.SIGKILL)
    assert handed["dataset"]["train"]["text"] == ["doc"]


@pytest.mark.parametrize("tool_sigterm", [signal.SIG_DFL, signal.SIG_IGN], ids=["default", "ignored-by-the-tool"])
def test_a_tokenizer_that_fails_to_load_ends_the_input_load_at_once(tmp_path, monkeypatch, tool_sigterm):
    """SIGTERM is how the tool stops its load, even where the tool's own process ignores it."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _endless_input)
    loads = []

    def failing_tokenizer(config):
        loads.append(_started_load(tmp_path))
        raise OSError("model is not a model repository")

    began = time.monotonic()
    with _disposition(signal.SIGTERM, tool_sigterm), pytest.raises(OSError, match="not a model repository"):
        _bake(tmp_path, monkeypatch, load_tokenizer=failing_tokenizer)
    assert time.monotonic() - began < _WAIT_S, "the tool waited for the input load before raising"
    assert not _is_running(loads[0]), "the input load outlived the tool's error"
    assert not os.path.exists(tmp_path / "input.incomplete"), "the stopped load left its partial output"


def _exit(signum, frame):
    sys.exit(128 + signum)


def _time_out(signum, frame):
    raise TimeoutError("the caller's deadline passed")


@pytest.mark.parametrize(
    "signum, handler, raised",
    [(signal.SIGTERM, _exit, SystemExit), (signal.SIGALRM, _time_out, TimeoutError)],
    ids=["sigterm", "a-handler-raising-an-oserror"],
)
def test_a_signal_while_the_input_loads_ends_the_load_at_once(tmp_path, monkeypatch, signum, handler, raised):
    """prepare_dataset.py turns SIGTERM into an exit, and a caller's handler may raise an OSError of its own. Raised
    while the tool waits for its input, neither must wait for the rest of the load."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _endless_input)
    loads, timers = [], []

    def tokenizer_then_signal(config):
        loads.append(_started_load(tmp_path))
        timers.append(threading.Timer(0.5, os.kill, (os.getpid(), signum)))
        timers[0].start()
        return "tokenizer"

    began = time.monotonic()
    with _disposition(signum, handler):
        try:
            with pytest.raises(raised):
                _bake(tmp_path, monkeypatch, load_tokenizer=tokenizer_then_signal)
        finally:
            for timer in timers:
                timer.cancel()
                timer.join()
    assert time.monotonic() - began < _WAIT_S, "the tool waited for the input load"
    assert not _is_running(loads[0]), "the input load outlived the tool's exit"
    assert not os.path.exists(tmp_path / "input.incomplete"), "the stopped load left its partial output"


@pytest.mark.parametrize(
    "signum, raised",
    [(signal.SIGINT, KeyboardInterrupt), (signal.SIGTERM, SystemExit)],
    ids=["ctrl-c", "sigterm-to-the-process-group"],
)
def test_a_stop_that_reaches_the_load_too_lets_its_cleanup_finish(tmp_path, monkeypatch, signum, raised):
    """Ctrl-C, or a scheduler's SIGTERM to the process group, reaches the tool and its load together, so the tool's own
    SIGTERM lands while the load removes its partial output."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _endless_input)

    def tokenizer_stopped_with_the_load(config):
        os.kill(_started_load(tmp_path), signum)
        assert _appears(str(tmp_path / "cleaning")), "the stopped load never began its cleanup"
        raise raised

    with _disposition(signal.SIGINT, signal.default_int_handler), pytest.raises(raised):
        _bake(tmp_path, monkeypatch, load_tokenizer=tokenizer_stopped_with_the_load)
    assert not os.path.exists(tmp_path / "input.incomplete"), "the tool's stop cut the load's cleanup short"


def test_a_sigint_after_the_tools_sigterm_does_not_cut_the_load_cleanup_short(tmp_path, monkeypatch):
    """The tool may handle a Ctrl-C and send its SIGTERM before the load handles the SIGINT that reached them both."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _endless_input)

    def tokenizer_stopping_the_load_twice(config):
        load = _started_load(tmp_path)
        os.kill(load, signal.SIGTERM)
        assert _appears(str(tmp_path / "cleaning")), "the stopped load never began its cleanup"
        os.kill(load, signal.SIGINT)
        return "tokenizer"

    with _disposition(signal.SIGINT, signal.default_int_handler):
        with pytest.raises(RuntimeError, match=f"exited with code {128 + signal.SIGTERM} "):
            _bake(tmp_path, monkeypatch, load_tokenizer=tokenizer_stopping_the_load_twice)
    assert not os.path.exists(tmp_path / "input.incomplete"), "the SIGINT cut the load's cleanup short"


def test_a_load_stopped_alone_exits_past_the_threads_it_runs(tmp_path, monkeypatch):
    """A process's normal exit waits for its non-daemon threads, and nothing bounds the tool's wait for its input."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_running_a_thread_while_it_loads)

    def tokenizer_stopping_the_load(config):
        os.kill(_started_load(tmp_path), signal.SIGTERM)
        return "tokenizer"

    began = time.monotonic()
    with pytest.raises(RuntimeError, match=f"exited with code {128 + signal.SIGTERM} "):
        _bake(tmp_path, monkeypatch, load_tokenizer=tokenizer_stopping_the_load)
    assert time.monotonic() - began < _WAIT_S, "the stopped load waited for its thread"


def test_a_sigint_the_tool_ignores_leaves_the_load_running(tmp_path, monkeypatch):
    """A shell without job control starts a background command with SIGINT ignored: a Ctrl-C that reaches its process
    group must leave the bake running."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_interrupted_with_its_process_group)
    with _disposition(signal.SIGINT, signal.SIG_IGN):
        handed = _bake(tmp_path, monkeypatch)
    assert handed["dataset"]["train"]["text"] == ["doc"]


def test_a_load_that_ignores_sigterm_is_killed(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_ignoring_sigterm)
    monkeypatch.setattr(prepare_dataset_tool, "_LOAD_STOP_S", 0.5)
    loads = []

    def failing_tokenizer(config):
        loads.append(_started_load(tmp_path))
        raise OSError("model is not a model repository")

    with pytest.raises(OSError, match="not a model repository"):
        _bake(tmp_path, monkeypatch, load_tokenizer=failing_tokenizer)
    assert _ends(loads[0]), "a load that ignores SIGTERM outlived the tool's error"


def test_a_sigterm_while_the_tool_waits_for_its_stopped_load_kills_it(tmp_path, monkeypatch):
    """The wait for a load deaf to SIGTERM outlasts the test, so only the kill after the interrupted wait ends it."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _input_ignoring_sigterm)
    monkeypatch.setattr(prepare_dataset_tool, "_LOAD_STOP_S", _ENDLESS_LOAD_S)
    loads, timers = [], []

    def failing_tokenizer_then_sigterm(config):
        loads.append(_started_load(tmp_path))
        timers.append(threading.Timer(0.5, os.kill, (os.getpid(), signal.SIGTERM)))
        timers[0].start()
        raise OSError("model is not a model repository")

    began = time.monotonic()
    with _disposition(signal.SIGTERM, _exit):
        try:
            with pytest.raises(SystemExit):
                _bake(tmp_path, monkeypatch, load_tokenizer=failing_tokenizer_then_sigterm)
        finally:
            for timer in timers:
                timer.cancel()
                timer.join()
    assert time.monotonic() - began < _WAIT_S, "the tool waited out its stopped load"
    assert _ends(loads[0]), "the load outlived the tool's exit"


def test_the_input_load_dies_with_the_tool(tmp_path, monkeypatch):
    """A tool killed outright while its input loads (SIGKILL, the OOM killer) takes the load's process with it."""
    monkeypatch.setattr(prepare_dataset_tool, "load_input_dataset", _endless_input)
    args, config, _ = _stub_the_tool(tmp_path, monkeypatch, load_tokenizer=lambda config: time.sleep(_ENDLESS_LOAD_S))
    tool = multiprocessing.get_context("fork").Process(
        target=prepare_dataset_tool.run_dataset_preparation, args=(args, config)
    )
    tool.start()
    try:
        load = _started_load(tmp_path)
    finally:
        tool.kill()
        tool.join()
    assert _ends(load), "the input load outlived the tool"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
