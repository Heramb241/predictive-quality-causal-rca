"""Step 6: can the PC algorithm find the causal graph from the data alone?"""
import pandas as pd
from causallearn.search.ConstraintBased.PC import pc

from src.dag import EDGES, REPORTS, draw
from src.simulate import N, SEED, simulate


def discover(d, alpha=0.01):
    """Return (directed edges, undirected edges) found by PC."""
    d = d.assign(machine=d["machine"] == "B", shift=d["shift"] == "night").astype(float)
    # shortcut: Fisher's z assumes linear, normal data; switch to a kernel test if effects are strongly curved
    marks = pc(d.to_numpy(), alpha=alpha, indep_test="fisherz", show_progress=False).G.graph
    names, k = list(d.columns), len(d.columns)
    # causal-learn writes a -> b as marks[a, b] = -1 and marks[b, a] = 1, and a - b as -1 both ways
    directed = {(names[a], names[b]) for a in range(k) for b in range(k) if marks[a, b] == -1 and marks[b, a] == 1}
    undirected = {frozenset((names[a], names[b])) for a in range(k) for b in range(a) if marks[a, b] == marks[b, a] == -1}
    return directed, undirected


def compare(directed, undirected):
    """Sort the true edges by what PC made of them, and count edges that do not exist."""
    true = {frozenset(e): e for e in EDGES}
    found = {frozenset(e) for e in directed} | undirected
    return {
        "correct": [e for e in EDGES if e in directed],
        "no_direction": [e for e in EDGES if frozenset(e) in undirected],
        "wrong_direction": [e for e in EDGES if e[::-1] in directed],
        "missing": [e for e in EDGES if frozenset(e) not in found],
        "invented": [tuple(sorted(e)) for e in found - set(true)],
    }


if __name__ == "__main__":
    results = {n: compare(*discover(simulate(n, SEED))) for n in (500, 2000, 5000, N)}
    table = pd.DataFrame({n: {k: len(v) for k, v in r.items()} for n, r in results.items()}).T
    table.to_csv(REPORTS / "b6_discovery.csv", index_label="parts")
    print(table)
    for n, r in results.items():
        print(n, {k: v for k, v in r.items() if k != "correct" and v})
    draw(REPORTS / "b6_discovered_graph.png", undirected=results[N]["no_direction"])
