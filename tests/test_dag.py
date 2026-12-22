import pytest

nx = pytest.importorskip("networkx")

from src.dag import POSITIONS, graph
from src.simulate import simulate


def test_graph_is_acyclic_and_covers_every_simulated_variable():
    g = graph()
    assert nx.is_directed_acyclic_graph(g)
    assert set(g) == set(simulate(10).columns) == set(POSITIONS)
    assert "defect" not in nx.descendants(g, "shift")


def test_humidity_alone_closes_the_backdoor_path():
    g = graph()
    g.remove_edge("melt_temp", "defect")
    assert not nx.is_d_separator(g, {"melt_temp"}, {"defect"}, set())
    assert nx.is_d_separator(g, {"melt_temp"}, {"defect"}, {"humidity"})
