#!/usr/bin/env python
"""A coordinated map's forked workers hold their parent's objects in gc's permanent generation, so no collection there
walks them, and the parent gets them back in the collected generations once the outermost operation returns or
raises."""

import gc

import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import _parent_objects_frozen, coordinated_map

# Made by the parent before any map, so every worker inherits it.
_PARENT_OBJECT = [object()]


def _is_collected_here(obj) -> bool:
    """Whether a collection in this process walks ``obj``: ``gc.get_objects`` lists the collected generations and
    leaves out the permanent one."""
    return any(tracked is obj for tracked in gc.get_objects())


def _report_parent_object(batch):
    return {"walked": [_is_collected_here(_PARENT_OBJECT)] * len(batch["id"])}


def _fail(batch):
    raise ValueError("the map failed")


def test_forked_workers_never_walk_the_parent_objects(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    assert _is_collected_here(_PARENT_OBJECT)
    dataset = Dataset.from_dict({"id": list(range(8))})
    out = coordinated_map(
        dataset, _report_parent_object, desc="report", batched=True, num_proc=2, remove_columns=["id"]
    )
    assert out["walked"] == [False] * 8
    assert _is_collected_here(_PARENT_OBJECT)


def test_the_parent_gets_its_objects_back_when_the_map_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    with pytest.raises(ValueError, match="the map failed"):
        coordinated_map(Dataset.from_dict({"id": list(range(8))}), _fail, desc="fail", batched=True, num_proc=2)
    assert _is_collected_here(_PARENT_OBJECT)


def test_a_nested_block_leaves_the_outer_objects_frozen():
    with _parent_objects_frozen():
        with _parent_objects_frozen():
            pass
        assert not _is_collected_here(_PARENT_OBJECT)
    assert _is_collected_here(_PARENT_OBJECT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
