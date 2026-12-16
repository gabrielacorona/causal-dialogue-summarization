import json
import matplotlib.pyplot as plt
import networkx as nx
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "..", "outputs", "run_C1E001", "results_C1E001.json")

# Create a small toy causal chain for demonstration if JSON not found, otherwise extract from JSON
demo_edges = []
if os.path.exists(data_path):
    with open(data_path, "r") as f:
        data = json.load(f)
    if "human_eval" in data and "human_links" in data["human_eval"]:
        # take first 10 links
        for l in data["human_eval"]["human_links"][:10]:
            demo_edges.append((f"T{l['source_idx']}", f"T{l['target_idx']}"))
else:
    demo_edges = [("T10", "T12"), ("T12", "T15"), ("T12", "T14"), ("T15", "T20"), ("T14", "T20")]

G = nx.DiGraph()
G.add_edges_from(demo_edges)

plt.figure(figsize=(8, 5))
pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos, with_labels=True, node_size=1500, node_color="lightblue", font_size=10, font_weight="bold", arrows=True, arrowsize=20)
plt.title("Sample Causal Chain (Dialogue Graph)")
out_path = os.path.join(BASE_DIR, "..", "outputs", "demo_causal_graph.png")
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved to {out_path}")
