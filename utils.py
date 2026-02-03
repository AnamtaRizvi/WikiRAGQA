import networkx as nx
import matplotlib.pyplot as plt
import pickle
import numpy as np
import torch
import os
from sentence_transformers import SentenceTransformer, util

def list_files_ending_with(directory: str, suffix: str = "gpickle"):
    """
    Lists all files in the specified directory that end with the given suffix.

    Args:
        directory (str): Path to the directory.
        suffix (str): Suffix to filter files by (default is "gpickle").

    Returns:
        List[str]: A list of matching filenames.
    """
    try:
        files = [
            f for f in os.listdir(directory)
            if os.path.isfile(os.path.join(directory, f)) and f.endswith(suffix)
        ]
        return files
    except FileNotFoundError:
        print(f"The directory '{directory}' does not exist.")
        return []

def load_graph(graph_path):
    G = None
    with open(graph_path, "rb") as f:
        G = pickle.load(f)
    return G

def visualize_graph(G,  max_nodes=50):
    # Load the graph
    # G = load_graph(graph_path)
    # Limit to a subgraph if too big
    if len(G.nodes) > max_nodes:
        print("max nodes reached")
        G = G.subgraph(list(G.nodes)[:max_nodes])

    pos = nx.kamada_kawai_layout(G)  # Or use spring_layout

    plt.figure(figsize=(14, 10))

    # Draw nodes
    nx.draw_networkx_nodes(G, pos, node_size=500, node_color="lightblue")

    # Separate edges by type
    structural_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("type") == "structural"]
    keyword_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("type") == "keyword"]

    # Draw edges with different styles
    nx.draw_networkx_edges(G, pos, edgelist=structural_edges, edge_color="gray", width=2, label="Structural")
    nx.draw_networkx_edges(G, pos, edgelist=keyword_edges, edge_color="green", style="dashed", width=2, label="Keyword")

    # Draw labels (use title or index for clarity)
    node_labels = {node: f"{data['title']}[{data['index']}]" for node, data in G.nodes(data=True)}
    nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=8)

    # Legend and display
    plt.title("GNN-Ret Passage Graph", fontsize=16)
    plt.axis("off")
    plt.legend(["Structural", "Keyword"], loc="upper right")
    plt.tight_layout()
    plt.show()



def get_top_k_passages(G, k: int = 5, use_gnn_score: bool = True):
    """Return top-k passages sorted by score (updated or initial)."""


    score_field = "updated_score" if use_gnn_score else "initial_score"

    # Check the score field exists
    if not all(score_field in data for _, data in G.nodes(data=True)):
        raise ValueError(f"Score field '{score_field}' missing in graph nodes.")

    ranked_nodes = sorted(G.nodes(data=True), key=lambda x: x[1][score_field])

    top_k_passages = [
        {"title": node[0][0], "index": node[0][1], "text": node[1]["text"], "score": node[1][score_field]}
        for node in ranked_nodes[:k]
    ]

    return top_k_passages





# Reload SBERT model
embedder = SentenceTransformer("sentence-transformers/multi-qa-mpnet-base-cos-v1")


def compute_distances(G, question, prev_scores=None, alpha=0.5, beta=0.9, embedder=None, debug=False):
    if embedder is None:
        print("embedder should not be None")
        return
    q_embed = embedder.encode(question, convert_to_tensor=True)

    for node_id, data in G.nodes(data=True):
        p_embed = embedder.encode(data["text"], convert_to_tensor=True)
        distance = 1 - util.cos_sim(q_embed, p_embed).item()
        data["initial_score"] = distance

    for node_id in G.nodes:
        h0 = G.nodes[node_id]["initial_score"]
        neighbor_scores = [G.nodes[j]["initial_score"] for j in G.neighbors(node_id)]
        min_neighbor = min(neighbor_scores) if neighbor_scores else h0
        h1 = alpha * h0 + (1 - alpha) * min_neighbor

        if prev_scores:
            h1 = beta * h1 + (1 - beta) * prev_scores.get(node_id, h1)

        G.nodes[node_id]["updated_score"] = h1

    return G

# def compute_distances(G, question: str, save_path: str = None, alpha: float = 0.5, debug=False):
#     """Compute initial semantic distances between a question and each passage node in a graph."""

#     # Encode the question
#     q_embed = embedder.encode(question, convert_to_tensor=True)

#     # Step 1: Compute initial distances
#     for node_id, data in G.nodes(data=True):
#         p_embed = embedder.encode(data["text"], convert_to_tensor=True)
#         similarity = util.cos_sim(q_embed, p_embed).item()
#         distance = 1 - similarity
#         G.nodes[node_id]["initial_score"] = distance

#     # Step 2: Apply GNN update
#     for node_id in G.nodes:
#         h_i_0 = G.nodes[node_id]["initial_score"]
#         neighbor_scores = [G.nodes[j]["initial_score"] for j in G.neighbors(node_id)]
#         h_i_1 = alpha * h_i_0 + (1 - alpha) * min(neighbor_scores) if neighbor_scores else h_i_0
#         G.nodes[node_id]["updated_score"] = h_i_1

#     # Step 3: Inspect results
#     if debug:
#         for node_id, data in G.nodes(data=True):
#             print("text:", data["text"])
#             print(f"initial (SBERT) distance for {node_id}: {data['initial_score']:.4f}")
#             print(f"updated (GNN) distance for {node_id}: {data['updated_score']:.4f}")
#             print("+++++++++++++")

#     return G


def visualize_distances(G, title: str = None):
    nodes = list(G.nodes)
    labels = [f"{n[0]}[{n[1]}]" for n in nodes]
    initial_scores = [G.nodes[n]["initial_score"] for n in nodes]
    updated_scores = [G.nodes[n].get("updated_score", G.nodes[n]["initial_score"]) for n in nodes]

    x = np.arange(len(nodes))
    width = 0.35

    plt.figure(figsize=(12, 6))
    plt.bar(x - width/2, initial_scores, width, label='Initial (SBERT)', color='lightblue')
    plt.bar(x + width/2, updated_scores, width, label='Updated (GNN-Ret)', color='orange')

    plt.xlabel("Passage (Title[Index])")
    plt.ylabel("Semantic Distance (Lower is Better)")
    plt.title(title or "Semantic Distance: Initial vs GNN-Updated")
    plt.xticks(ticks=x, labels=labels, rotation=90)
    plt.legend()
    plt.tight_layout()
    plt.show()


def _evaluate_with_mode(G, question, gold_answer, k=5, use_gnn_score=True, label="GNN", debug=False):
    """
    Retrieves top-k passages and evaluates with LLM.

    Args:
        G (nx.Graph): Graph with scored passages.
        question (str): Question to answer.
        gold_answer (str): Ground-truth answer.
        use_gnn_score (bool): Whether to use GNN-updated scores or SBERT.
        label (str): Display label for mode.
        debug (bool): If True, print passages.

    Returns:
        dict: Evaluation result from LLM
    """

    top_passages = get_top_k_passages(G, k=k, use_gnn_score=use_gnn_score)
    context = [p["text"] for p in top_passages]

    print(f"\n📚 Top-{k} Passages ({label}):")
    for i, p in enumerate(top_passages, 1):
        print(f"{i}. ({p['title']}[{p['index']}])\n{p['text']}\nScore: {p['score']:.4f}\n")

    eval_result = answer_and_evaluate_from_llm(context, question, gold_answer)

    print(f"📊 {label} Evaluation Result: {eval_result}")
    return eval_result