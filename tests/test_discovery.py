import pytest

pytest.importorskip("causallearn")

from src.dag import EDGES
from src.discovery import compare, discover
from src.simulate import simulate


def test_compare_sorts_edges():
    directed = {("moisture", "defect"), ("defect", "pressure"), ("shift", "machine")}
    r = compare(directed, {frozenset(("humidity", "shift"))})
    assert r["correct"] == [("moisture", "defect")]
    assert r["wrong_direction"] == [("pressure", "defect")]
    assert r["no_direction"] == [("humidity", "shift")]
    assert r["invented"] == [("machine", "shift")]
    assert len(r["missing"]) == len(EDGES) - 3


def test_pc_finds_all_edges_but_cannot_direct_those_at_humidity():
    r = compare(*discover(simulate()))
    assert not (r["missing"] or r["invented"] or r["wrong_direction"])
    assert set(r["no_direction"]) == {("humidity", "moisture"), ("humidity", "melt_temp"), ("humidity", "shift")}
