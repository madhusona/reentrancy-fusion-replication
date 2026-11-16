"""Regenerate the three stored embedding files.

The bytecode (llm_embeddings.pkl) and DeepWalk (deepwalk_embeddings.pkl) parts reproduce, line for line, the code
that originally created those files (an earlier Kaggle notebook of this project). The code that created
llm_cfg.pkl was not preserved; the function below is a reconstruction (CodeBERT on the raw DOT text of each CFG,
truncated to 512 tokens, mean pooling). The notebook's provenance check reproduces the stored vectors exactly with
these settings (cosine 1.000 for the contracts checked), for both CodeBERT files.

DeepWalk and GPU-dependent steps are random, so regenerated vectors are close to, not identical with, the stored ones.

Usage: python make_embeddings.py <names.txt> <bytecode_dir> <binarycode_dir> <output_dir>
"""
import os
import pickle
import re
import sys

import networkx as nx
import torch
from node2vec import Node2Vec
from transformers import AutoModel, AutoTokenizer

names_path, bytecode_dir, graph_dir, out_dir = sys.argv[1:5]
os.makedirs(out_dir, exist_ok=True)
with open(names_path) as handle:
    file_names = [line.strip().split(".")[0] for line in handle if line.strip()]

tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base")
model = AutoModel.from_pretrained("microsoft/codebert-base")


def get_llm_embedding(text):
    # original: truncation at 512 tokens, mean over all token vectors (including special tokens)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()


def parse_graph(file_path):
    # original DOT reader of the earlier notebook (reads block nodes and block -> block edges)
    graph = nx.DiGraph()
    with open(file_path) as handle:
        content = handle.read()
    for node_id, label in re.findall(r'(\w+)\s+\[label="(.+?)"\]', content):
        graph.add_node(node_id, label=label)
    for src, dst, color in re.findall(r"(\w+)\s+->\s+(\w+)\s+\[color=(\w+)\]", content):
        graph.add_edge(src, dst, color=color)
    return graph


# ---- bytecode view: creation bytecode = first 'Binary:' block of each .sol file
llm_embeddings = {}
for cid in file_names:
    with open(os.path.join(bytecode_dir, f"{cid}.sol")) as handle:
        bytecode = re.search(r"Binary:\s*([0-9a-fA-F]+)", handle.read()).group(1)
    llm_embeddings[cid] = get_llm_embedding(bytecode)
with open(os.path.join(out_dir, "llm_embeddings.pkl"), "wb") as handle:
    pickle.dump(llm_embeddings, handle)

# ---- DeepWalk view: node2vec with p = q = 1, trained separately for each contract's CFG
deepwalk_embeddings = {}
for cid in file_names:
    graph = parse_graph(os.path.join(graph_dir, f"{cid}.txt"))
    walker = Node2Vec(graph, dimensions=64, walk_length=10, num_walks=80, workers=4)
    fitted = walker.fit(window=10, min_count=1, batch_words=4)
    deepwalk_embeddings[cid] = {str(node): fitted.wv[str(node)] for node in graph.nodes}
with open(os.path.join(out_dir, "deepwalk_embeddings.pkl"), "wb") as handle:
    pickle.dump(deepwalk_embeddings, handle)

# ---- CFG text view (reconstruction): CodeBERT on the raw DOT text of each CFG
llm_cfg = {}
for cid in file_names:
    with open(os.path.join(graph_dir, f"{cid}.txt")) as handle:
        llm_cfg[cid] = get_llm_embedding(handle.read())
with open(os.path.join(out_dir, "llm_cfg.pkl"), "wb") as handle:
    pickle.dump(llm_cfg, handle)
print("written to", out_dir)
