"""Step 1: the causal graph, drawn from process knowledge and not learned from data."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

REPORTS = Path(__file__).resolve().parent.parent / "reports"

EDGES = [
    ("humidity", "moisture"), ("humidity", "melt_temp"), ("humidity", "shift"),
    ("moisture", "defect"), ("melt_temp", "defect"), ("pressure", "defect"),
    ("cooling_time", "defect"), ("machine", "defect"),
]
POSITIONS = {
    "humidity": (0, 2), "shift": (0, 0.4), "moisture": (1.5, 3), "melt_temp": (1.5, 2),
    "pressure": (1.5, 1.2), "cooling_time": (1.5, 0.4), "machine": (3, 0.4), "defect": (3, 2),
}
COLORS = {"humidity": "#f47230", "melt_temp": "#257de0", "defect": "#191919"}
ROLES = {"humidity": "confounder", "melt_temp": "treatment", "defect": "outcome", "shift": "no effect",
         "machine": "changes the\npressure effect"}


def graph():
    return nx.DiGraph(EDGES)


def draw(path, undirected=()):
    """Draw the graph; edges in `undirected` get no arrowhead and a dashed orange line."""
    fig, ax = plt.subplots(figsize=(9, 5))
    directed = [e for e in EDGES if e not in undirected]
    options = {"ax": ax, "node_size": 5200, "width": 1.5}
    nx.draw_networkx_edges(graph(), POSITIONS, directed, arrowsize=18, edge_color="#666666", **options)
    if undirected:
        nx.draw_networkx_edges(graph(), POSITIONS, list(undirected), arrowstyle="-", arrows=True, style="--", edge_color="#f47230", **options)
    for node, (x, y) in POSITIONS.items():
        color = COLORS.get(node, "#666666")
        label = node.replace("_", " ") + (f"\n({ROLES[node]})" if node in ROLES else "")
        ax.text(x, y, label, ha="center", va="center", fontsize=10, color="#191919",
                bbox={"boxstyle": "round,pad=0.5", "fc": "white", "ec": color, "lw": 2})
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw(REPORTS / "b1_dag.png")
