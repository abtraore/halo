#!/usr/bin/env python
"""``patch_datasets_result_wait``: datasets' parallel operations on a forked pool read their workers' results until
every job has returned, not until a read of the empty queue times out after the last one, through a manager's queue
or through the pipe a ``_results_inherited`` block hands the workers it forks. Either way every result arrives whole
or the reads raise, and the pipe serves only the block's own thread and process, one read at a time."""

import contextlib
import errno
import os
import signal
import threading
import time
import types

import multiprocess
import pytest
from datasets import Dataset
from datasets import arrow_dataset as hf_arrow_dataset
from datasets.utils import py_utils as hf_py_utils

from halo.data.pipeline import coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import (
    _read_until_every_job_returns,
    _results_inherited,
    coordinated_map,
    patch_datasets_result_wait,
)

# Long enough for any read here to end, short enough that a read which never ends fails the test instead of hanging it.
_READ_DEADLINE_S = 20


class _Unpicklable:
    def __reduce__(self):
        raise TypeError("this argument cannot be pickled")


def _results(count: int, fail: bool = False, argument=None):
    yield from range(count)
    if fail:
        raise ValueError("the job failed")


def _large_results(count: int, fill: int):
    """Results far larger than a pipe's atomic write, so two jobs writing them at once without a lock interleave."""
    for _ in range(count):
        yield bytes([fill]) * 2**18


def _yielding_a_result_that_cannot_cross():
    yield 0
    yield _Unpicklable()


def _dying():
    yield from ()
    os._exit(1)


def _dying_halfway_through_a_result():
    """Writes half of its one result to the pipe its worker inherited, then exits holding the pipe's lock."""
    write = os.write

    def writing_half_then_dying(fd, data):
        write(fd, data[: len(data) // 2])
        os._exit(1)

    os.write = writing_half_then_dying  # in the worker's own process
    yield bytes(2**16)


def _breaking_off_halfway_through_a_result():
    """Writes half of its one result to the pipe its worker inherited, then raises, as a signal handler can."""
    write = os.write

    def writing_half_then_raising(fd, data):
        write(fd, data[: len(data) // 2])
        raise OSError(errno.EIO, "the write broke off")

    os.write = writing_half_then_raising  # in the worker's own process
    yield bytes(2**16)


def _losing_part_of_a_result():
    """Writes half of each frame to the pipe its worker inherited and reports it all written, as bytes lost on the way
    would leave it."""
    write = os.write

    def writing_half(fd, data):
        write(fd, data[: len(data) // 2])
        return len(data)

    os.write = writing_half  # in the worker's own process
    yield bytes(2**16)


def _writing_a_large_result_through_interruptions():
    """Yields a small result, then a large one while a timer interrupts the worker every 5 ms with a signal whose
    handler returns, which cuts short a write blocked on the full pipe."""
    signal.signal(signal.SIGALRM, lambda signum, frame: None)  # in the worker's own process
    signal.setitimer(signal.ITIMER_REAL, 0.005, 0.005)
    yield 0
    yield bytes(range(256)) * 2**14
    signal.setitimer(signal.ITIMER_REAL, 0)


def _counting_slowly(count: int):
    for value in range(count):
        time.sleep(0.02)
        yield value


class _KeywordOnlyError(Exception):
    """An error pickle cannot rebuild, as its constructor takes no positional argument."""

    def __init__(self, *, url: str):
        super().__init__(f"{url} answered 503")


def _raising_an_error_with_a_cause():
    yield 0
    try:
        raise OSError("could not read the shard")
    except OSError as error:
        raise ValueError("invalid row") from error


def _raising_an_error_the_pool_cannot_rebuild():
    yield 0
    raise _KeywordOnlyError(url="https://images.example/1.png")


class _MarkerThatCannotBeQueued:
    def __reduce__(self):
        raise TypeError("this end marker cannot be pickled")


def _failing_where_no_end_marker_can_be_queued():
    coordinated_map_module._JobReturned = _MarkerThatCannotBeQueued  # in the worker's own copy of the module
    yield 0
    raise ValueError("the job failed")


class _PoolLosingItsWorkerAfterTheEndMarker:
    """A forked pool whose job queues its results and end marker, then loses its worker before the pool learns that the
    job returned: the job is never ready, and the pool replaces the worker while the reader waits on the job."""

    _ctx = multiprocess.get_context("fork")

    def __init__(self):
        self._pool = [types.SimpleNamespace(pid=1)]

    def apply_async(self, func, args):
        func(*args)
        return self

    def ready(self) -> bool:
        return False

    def wait(self, timeout: float) -> None:
        self._pool = [types.SimpleNamespace(pid=2)]


class _PoolRunningEachJobAsItIsHandedOver:
    """A forked pool whose jobs run in this process as the reader hands them over, so that every result of a job is
    in the pipe before the first read."""

    _ctx = multiprocess.get_context("fork")

    def __init__(self):
        self._pool = [types.SimpleNamespace(pid=1)]

    def apply_async(self, func, args):
        func(*args)
        return self

    def ready(self) -> bool:
        return True

    def get(self) -> None:
        return None


class _PoolRunningItsJobsWhenAskedIfReady:
    """A forked pool whose jobs run in this process when the reader first asks whether they are ready, which it does
    once a read of the empty queue has timed out: their results are then queued, and none is read yet."""

    _ctx = multiprocess.get_context("fork")

    def __init__(self):
        self._pool = [types.SimpleNamespace(pid=1)]
        self._waiting = []

    def apply_async(self, func, args):
        self._waiting.append((func, args))
        return self

    def ready(self) -> bool:
        while self._waiting:
            func, args = self._waiting.pop()
            func(*args)
        return True

    def get(self) -> None:
        return None


def _twice(batch):
    return {"twice": [2 * i for i in batch["id"]]}


class _ReadDeadline(BaseException):
    """Not an ``Exception``, so no handler in the reads takes it for an error of theirs."""


def _stop_the_reads(signum, frame):
    raise _ReadDeadline(f"the reads had not ended after {_READ_DEADLINE_S} s")


@contextlib.contextmanager
def _deadline():
    """Stops the reads in this thread with :class:`_ReadDeadline` once they outlast the deadline."""
    held = signal.signal(signal.SIGALRM, _stop_the_reads)
    signal.setitimer(signal.ITIMER_REAL, _READ_DEADLINE_S)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, held)


def _read(pool, func, kwargs_iterable) -> tuple[list, Exception | None]:
    """The results the reader yields and the error it raises, read within the deadline in this thread: the one that
    forked the pool, as in datasets' map, and the only one a block's pipe serves."""
    results, error = [], None
    with _deadline():
        try:
            for result in _read_until_every_job_returns(pool, func, kwargs_iterable=kwargs_iterable):
                results.append(result)
        except Exception as raised:
            error = raised
    return results, error


@pytest.fixture(params=["manager", "inherited"])
def transport(request):
    """What the jobs of a forked pool put their results on: a manager's queue, or the pipe the workers inherit from a
    ``_results_inherited`` block around the pool's fork."""
    assert coordinated_map_module._inherited_results is None
    with _results_inherited() if request.param == "inherited" else contextlib.nullcontext():
        yield request.param


@pytest.fixture
def managers(monkeypatch) -> list:
    """The contexts each manager a read starts comes from, one per manager."""
    started, start = [], multiprocess.context.BaseContext.Manager

    def counted(context):
        started.append(context)
        return start(context)

    monkeypatch.setattr(multiprocess.context.BaseContext, "Manager", counted)
    return started


@pytest.fixture
def pool(transport):
    with multiprocess.get_context("fork").Pool(2) as workers:
        yield workers


def test_the_reads_end_once_every_job_has_returned(pool, monkeypatch):
    """Each read of the empty queue waits longer than the deadline, so a read that ends only when one times out fails.
    Two workers take the third job only after a first job's marker, so reads that end at the first marker miss rows."""
    monkeypatch.setattr(coordinated_map_module, "_RESULT_POLL_S", 2 * _READ_DEADLINE_S)
    results, error = _read(pool, _results, [{"count": 3}, {"count": 2}, {"count": 1}])
    assert error is None
    assert sorted(results) == [0, 0, 0, 1, 1, 2]


def test_large_results_of_jobs_running_at_once_arrive_whole(pool):
    results, error = _read(pool, _large_results, [{"count": 16, "fill": 1}, {"count": 16, "fill": 2}])
    assert error is None
    assert sorted(results) == [bytes([1]) * 2**18] * 16 + [bytes([2]) * 2**18] * 16


def test_the_results_of_jobs_that_return_after_a_read_timed_out_arrive(transport):
    """The reader finds every job ready with their results still queued, and reads them before it ends."""
    results, error = _read(_PoolRunningItsJobsWhenAskedIfReady(), _results, [{"count": 2}])
    assert error is None
    assert sorted(results) == [0, 1]


def test_a_job_error_raises_after_every_result(pool, monkeypatch):
    """A job that raises still queues its end marker, so the reads end without waiting on the empty queue."""
    monkeypatch.setattr(coordinated_map_module, "_RESULT_POLL_S", 2 * _READ_DEADLINE_S)
    results, error = _read(pool, _results, [{"count": 2, "fail": True}, {"count": 1}])
    assert isinstance(error, ValueError) and str(error) == "the job failed"
    assert sorted(results) == [0, 0, 1]


def test_a_job_the_pool_cannot_hand_to_a_worker_raises_after_every_result(pool):
    """The pool fails such a job without running it, so no end marker ever comes for it."""
    results, error = _read(pool, _results, [{"count": 2}, {"count": 1, "argument": _Unpicklable()}])
    assert isinstance(error, TypeError) and "cannot be pickled" in str(error)
    assert sorted(results) == [0, 1]


def test_a_job_error_keeps_its_cause_in_the_worker_traceback(pool):
    results, error = _read(pool, _raising_an_error_with_a_cause, [{}])
    assert isinstance(error, ValueError) and str(error) == "invalid row"
    assert "OSError: could not read the shard" in str(error.__cause__)
    assert results == [0]


def test_an_error_the_pool_cannot_rebuild_raises_with_its_traceback(pool):
    """Rebuilding it would kill the pool's result handler, and the reads would wait forever for the job to be ready."""
    results, error = _read(pool, _raising_an_error_the_pool_cannot_rebuild, [{}])
    assert isinstance(error, RuntimeError) and "cannot cross processes" in str(error)
    assert "_KeywordOnlyError: https://images.example/1.png answered 503" in str(error)
    assert results == [0]


def test_a_job_error_outranks_an_end_marker_that_cannot_be_queued(pool):
    results, error = _read(pool, _failing_where_no_end_marker_can_be_queued, [{}])
    assert isinstance(error, ValueError) and str(error) == "the job failed"
    assert results == [0]


def test_a_result_that_cannot_cross_raises_in_its_job(pool):
    """A queue's own writer thread would drop it and go on, and the reads would end without it or its error."""
    results, error = _read(pool, _yielding_a_result_that_cannot_cross, [{}])
    assert isinstance(error, TypeError) and "cannot be pickled" in str(error)
    assert results == [0]


def test_a_dead_worker_raises(pool):
    results, error = _read(pool, _dying, [{}])
    assert isinstance(error, RuntimeError) and "died before its job returned" in str(error)
    assert results == []


def test_a_worker_that_dies_halfway_through_a_result_raises():
    """The reader takes the half that came, its next reads time out and it finds the dead worker. A read of the whole
    result would wait for the rest forever: this process holds a write end of the pipe."""
    with _results_inherited(), multiprocess.get_context("fork").Pool(1) as pool:
        results, error = _read(pool, _dying_halfway_through_a_result, [{}])
    assert isinstance(error, RuntimeError) and "died before its job returned" in str(error)
    assert results == []


def test_a_job_whose_write_breaks_off_halfway_through_a_result_raises():
    """The part in the pipe is all that will come of the result, its end marker too: the reads end once the job has
    returned and raise its error, where waiting for the rest would never end."""
    with _results_inherited(), multiprocess.get_context("fork").Pool(1) as pool:
        results, error = _read(pool, _breaking_off_halfway_through_a_result, [{}])
    assert isinstance(error, OSError) and error.errno == errno.EIO
    assert results == []


def test_a_large_result_whose_writes_a_signal_cuts_short_arrives_whole():
    """The reads pause while the job writes, so its write blocks on the full pipe until the timer cuts it short: the
    job writes the rest, where the result and the end marker after it would be lost."""
    with _results_inherited(), multiprocess.get_context("fork").Pool(1) as pool, _deadline():
        reads = _read_until_every_job_returns(
            pool, _writing_a_large_result_through_interruptions, kwargs_iterable=[{}]
        )
        assert next(reads) == 0
        time.sleep(0.2)
        rest = list(reads)
    assert rest == [bytes(range(256)) * 2**14]


def test_results_lost_on_the_way_raise_once_every_job_has_returned():
    """The half that came holds the reads until the job has returned, and a job returns only once its end marker is
    queued, so the reads raise where they would end without the result."""
    with _results_inherited(), multiprocess.get_context("fork").Pool(1) as pool:
        results, error = _read(pool, _losing_part_of_a_result, [{}])
    assert isinstance(error, RuntimeError) and "results were lost" in str(error)
    assert results == []


def test_a_read_that_stops_early_leaves_the_blocks_next_reads_a_managers_queue(managers):
    """The results it left in the pipe would reach the next read."""
    with _results_inherited():
        reads = _read_until_every_job_returns(
            _PoolRunningEachJobAsItIsHandedOver(), _results, kwargs_iterable=[{"count": 5}]
        )
        assert next(reads) == 0
        reads.close()
        with multiprocess.get_context("fork").Pool(1) as pool:
            results, error = _read(pool, _results, [{"count": 2}])
    assert error is None
    assert sorted(results) == [0, 1]
    assert len(managers) == 1


def test_reads_one_after_another_in_a_block_each_take_its_pipe(managers):
    """As a map over a DatasetDict reads one pool per split inside one coordinated operation."""
    with _results_inherited():
        for count in (2, 3):
            with multiprocess.get_context("fork").Pool(2) as pool:
                results, error = _read(pool, _results, [{"count": count}, {"count": 1}])
            assert error is None
            assert sorted(results) == sorted([*range(count), 0])
    assert managers == []


def test_a_read_while_another_holds_the_pipe_takes_a_managers_queue(managers):
    """Two reads on one pipe would each take results of the other's jobs: here the holding read's last result and end
    marker wait in the pipe."""
    with _results_inherited(), multiprocess.get_context("fork").Pool(2) as pool:
        holding = _read_until_every_job_returns(
            _PoolRunningEachJobAsItIsHandedOver(), _results, kwargs_iterable=[{"count": 2}]
        )
        assert next(holding) == 0
        results, error = _read(pool, _results, [{"count": 3}, {"count": 1}])
        assert list(holding) == [1]
    assert error is None
    assert sorted(results) == [0, 0, 1, 2]
    assert len(managers) == 1


def test_a_read_in_another_thread_takes_a_managers_queue_and_outlives_the_block(managers):
    """The block's own thread closes the pipe on leaving it, which would cut short another thread's read from it."""
    first, results, errors = threading.Event(), [], []

    def read() -> None:
        try:
            with multiprocess.get_context("fork").Pool(1) as pool:
                for result in _read_until_every_job_returns(pool, _counting_slowly, kwargs_iterable=[{"count": 20}]):
                    results.append(result)
                    first.set()
        except Exception as error:
            errors.append(error)

    with _results_inherited():
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        assert first.wait(_READ_DEADLINE_S)
    reader.join(_READ_DEADLINE_S)
    assert not reader.is_alive(), f"the reads had not ended after {_READ_DEADLINE_S} s"
    assert errors == []
    assert results == list(range(20))
    assert len(managers) == 1


def test_a_block_opened_in_another_thread_while_one_is_open_makes_no_pipe(managers):
    """Its reads take a manager's queue, so the first block, leaving with the pipe it made, cuts none of them short."""
    first, results, errors = threading.Event(), [], []

    def read_in_a_block() -> None:
        try:
            with _results_inherited(), multiprocess.get_context("fork").Pool(1) as pool:
                for result in _read_until_every_job_returns(pool, _counting_slowly, kwargs_iterable=[{"count": 20}]):
                    results.append(result)
                    first.set()
        except Exception as error:
            errors.append(error)

    with _results_inherited():
        reader = threading.Thread(target=read_in_a_block, daemon=True)
        reader.start()
        assert first.wait(_READ_DEADLINE_S)
    reader.join(_READ_DEADLINE_S)
    assert not reader.is_alive(), f"the reads had not ended after {_READ_DEADLINE_S} s"
    assert errors == []
    assert results == list(range(20))
    assert len(managers) == 1
    assert coordinated_map_module._inherited_results is None


def test_blocks_opened_at_once_in_two_threads_each_close_the_pipe_they_made(monkeypatch, managers):
    """Both find no pipe open and make one, the reading thread's last, so its read takes its own pipe: the other block,
    leaving first, closes only the pipe it made."""
    other_inside, first, results, errors = threading.Event(), threading.Event(), [], []
    both_checked = threading.Barrier(2, timeout=_READ_DEADLINE_S)
    make = coordinated_map_module._InheritedResults

    def made_once_both_checked():
        both_checked.wait()  # each block has found no pipe open
        if threading.current_thread() is reader:
            assert other_inside.wait(_READ_DEADLINE_S)
        return make()

    monkeypatch.setattr(coordinated_map_module, "_InheritedResults", made_once_both_checked)

    def read_in_a_block() -> None:
        try:
            with _results_inherited(), multiprocess.get_context("fork").Pool(1) as pool:
                for result in _read_until_every_job_returns(pool, _counting_slowly, kwargs_iterable=[{"count": 20}]):
                    results.append(result)
                    first.set()
        except Exception as error:
            errors.append(error)

    reader = threading.Thread(target=read_in_a_block, daemon=True)
    reader.start()
    with _results_inherited():
        other_inside.set()
        assert first.wait(_READ_DEADLINE_S)
    reader.join(_READ_DEADLINE_S)
    assert not reader.is_alive(), f"the reads had not ended after {_READ_DEADLINE_S} s"
    assert errors == []
    assert results == list(range(20))
    assert managers == []
    assert coordinated_map_module._inherited_results is None


def _read_in_this_process(connection, own_block: bool) -> None:
    """Reads a pool of its own, inside a block of its own where ``own_block``, then sends back its results, its error
    and how many managers it started."""
    started, start = [], multiprocess.context.BaseContext.Manager

    def counted(context):
        started.append(context)
        return start(context)

    multiprocess.context.BaseContext.Manager = counted  # in this process's own copy
    with (
        _results_inherited() if own_block else contextlib.nullcontext(),
        multiprocess.get_context("fork").Pool(1) as pool,
    ):
        results, error = _read(pool, _results, [{"count": 3}])
    connection.send((results, repr(error), len(started)))


@pytest.mark.parametrize("own_block", [False, True], ids=["read-alone", "read-in-a-block-of-its-own"])
def test_a_read_in_a_process_forked_inside_the_block_takes_a_managers_queue(own_block):
    """Its main thread is the one that opened the block, and its pool's workers inherit the block's pipe too: a read
    there and one in this process would share it."""
    context = multiprocess.get_context("fork")
    receiving, sending = context.Pipe(duplex=False)
    with _results_inherited():
        process = context.Process(target=_read_in_this_process, args=(sending, own_block))
        process.start()
        assert receiving.poll(_READ_DEADLINE_S)
        sent = receiving.recv()
        process.join(_READ_DEADLINE_S)
    assert sent == ([0, 1, 2], "None", 1)


@pytest.mark.parametrize("outer_block", [False, True], ids=["before-any-block", "in-an-outer-block"])
def test_a_job_of_a_pool_forked_outside_the_block_raises(outer_block):
    """Its worker holds no pipe, or the outer block's, where its results would never reach the read."""
    with _results_inherited() if outer_block else contextlib.nullcontext():
        with multiprocess.get_context("fork").Pool(1) as pool, _results_inherited():
            results, error = _read(pool, _results, [{"count": 2}])
    assert isinstance(error, RuntimeError) and "forked outside the _results_inherited block" in str(error)
    assert results == []


def test_a_worker_that_dies_after_its_end_marker_raises(transport):
    results, error = _read(_PoolLosingItsWorkerAfterTheEndMarker(), _results, [{"count": 2}])
    assert isinstance(error, RuntimeError) and "died before its job returned" in str(error)
    assert sorted(results) == [0, 1]


def test_a_pool_that_does_not_fork_keeps_datasets_reader(monkeypatch):
    """Its workers and its manager would import Halo to rebuild the end marker."""
    reads = []

    def datasets_reader(pool, func, *, kwargs_iterable):
        reads.append(func)
        yield from func(**next(iter(kwargs_iterable)))

    monkeypatch.setattr(hf_py_utils, "iflatmap_unordered", datasets_reader)
    spawning = types.SimpleNamespace(_ctx=multiprocess.get_context("spawn"))
    assert list(_read_until_every_job_returns(spawning, _results, kwargs_iterable=[{"count": 2}])) == [0, 1]
    assert reads == [_results]


def test_a_block_inside_another_hands_back_the_outer_pipe_on_exit():
    with _results_inherited():
        outer = coordinated_map_module._inherited_results
        with _results_inherited():
            assert coordinated_map_module._inherited_results is not outer
        assert coordinated_map_module._inherited_results is outer
    assert coordinated_map_module._inherited_results is None


def test_a_block_closes_its_pipe_on_exit():
    with _results_inherited():
        pipe = coordinated_map_module._inherited_results
        ends = [pipe._reader, pipe._writer]
    for end in ends:
        with pytest.raises(OSError) as closed:
            os.fstat(end)
        assert closed.value.errno == errno.EBADF


def test_the_patch_installs_the_reader_once(monkeypatch):
    monkeypatch.setattr(hf_arrow_dataset, "iflatmap_unordered", hf_py_utils.iflatmap_unordered)
    patch_datasets_result_wait()
    patch_datasets_result_wait()
    assert hf_arrow_dataset.iflatmap_unordered is _read_until_every_job_returns


def _reader_with_another_parameter(pool, func, *, kwargs_iterable, chunksize=1):
    yield from ()


@pytest.mark.parametrize("datasets_own", [True, False], ids=["changed-signature", "replaced-by-another-library"])
def test_a_reader_the_patch_was_not_written_for_is_refused(monkeypatch, datasets_own):
    if datasets_own:
        monkeypatch.setattr(hf_py_utils, "iflatmap_unordered", _reader_with_another_parameter)
    monkeypatch.setattr(hf_arrow_dataset, "iflatmap_unordered", _reader_with_another_parameter)
    with pytest.raises(RuntimeError, match="no longer reads its workers"):
        patch_datasets_result_wait()


def test_a_coordinated_map_reads_its_workers_through_the_patched_reader(monkeypatch, tmp_path):
    reads = []

    def recording_reader(pool, func, *, kwargs_iterable):
        reads.append(func)
        return _read_until_every_job_returns(pool, func, kwargs_iterable=kwargs_iterable)

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(hf_arrow_dataset, "iflatmap_unordered", hf_py_utils.iflatmap_unordered)
    monkeypatch.setattr(coordinated_map_module, "_read_until_every_job_returns", recording_reader)
    dataset = Dataset.from_dict({"id": list(range(8))})
    out = coordinated_map(dataset, _twice, desc="twice", batched=True, num_proc=2, remove_columns=["id"])
    assert out["twice"] == [2 * i for i in range(8)]
    assert reads, "the map read its workers through datasets' own reader"


def test_a_coordinated_map_starts_no_manager(monkeypatch, tmp_path):
    """Its workers send their results through the pipe they inherited."""

    def no_manager(context):
        raise AssertionError("the map started a manager process to read its workers' results")

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(multiprocess.context.BaseContext, "Manager", no_manager)
    dataset = Dataset.from_dict({"id": list(range(8))})
    out = coordinated_map(dataset, _twice, desc="twice", batched=True, num_proc=2, remove_columns=["id"])
    assert out["twice"] == [2 * i for i in range(8)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
