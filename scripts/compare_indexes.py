"""
Phase 3 experiment, two parts:
  1. L2 distance vs cosine similarity: with normalised vectors they rank results identically.
  2. Exact (Flat) vs approximate (IVF, HNSW) FAISS indexes: speed and recall,
     on our real 487 vectors and on a ~100k-vector synthetic set.

Run after building the index: python -m scripts.compare_indexes
"""

import os

# torch, faiss and sklearn each ship their own OpenMP runtime. Running them
# multithreaded in one process deadlocked / segfaulted on macOS, so use 1 thread.
os.environ["OMP_NUM_THREADS"] = "1"

import time  # noqa: E402

import faiss
import numpy as np

from src.vectorstore import get_embeddings, load_index

K = 4
embeddings = get_embeddings()
store = load_index(embeddings)
vectors = store.index.reconstruct_n(0, store.index.ntotal)  # (487, 384) float32 matrix
print(f"Vectors: {vectors.shape}, norms min/max = "
      f"{np.linalg.norm(vectors, axis=1).min():.4f}/{np.linalg.norm(vectors, axis=1).max():.4f}")

# 50 test queries: the first sentence of 50 random chunks (paraphrase-like probes)
rng = np.random.default_rng(42)
texts = [store.docstore.search(store.index_to_docstore_id[i]).page_content
         for i in rng.choice(len(vectors), 50, replace=False)]
queries = np.array(embeddings.embed_documents([t.split(".")[0] for t in texts]), dtype="float32")

# ---------- Part 1: L2 vs cosine ----------
print("\n=== Part 1: L2 distance vs cosine similarity (normalised vectors) ===")
ip, l2 = faiss.IndexFlatIP(384), faiss.IndexFlatL2(384)
ip.add(vectors)
l2.add(vectors)
cos, ids_ip = ip.search(queries, K)
d2, ids_l2 = l2.search(queries, K)   # FAISS L2 returns *squared* distances
print(f"Top-{K} identical for {np.mean(np.all(ids_ip == ids_l2, axis=1)):.0%} of 50 queries")
print(f"Example: cosine = {cos[0, 0]:.4f}, squared L2 = {d2[0, 0]:.4f}, "
      f"2 - 2*cosine = {2 - 2 * cos[0, 0]:.4f}")


# ---------- Part 2: Flat vs IVF vs HNSW ----------
def benchmark(name, index, data, qs, truth, train=False, show_recall=True):
    start = time.perf_counter()
    if train:
        index.train(data)              # IVF must learn its cluster centres first
    index.add(data)
    build = time.perf_counter() - start
    start = time.perf_counter()
    _, ids = index.search(qs, K)
    per_query_ms = (time.perf_counter() - start) / len(qs) * 1000
    # recall@K: what fraction of the true top-K (from exact search) did we find?
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(ids, truth)])
    recall_text = f"recall@{K} {recall:.3f}" if show_recall else ""
    print(f"  {name:22s} build {build:7.2f}s   search {per_query_ms:7.3f} ms/query   {recall_text}")


def compare(data, qs, label, show_recall=True):
    print(f"\n=== Part 2: index types on {label}: {len(data):,} vectors ===")
    flat = faiss.IndexFlatIP(384)
    flat.add(data)
    _, truth = flat.search(qs, K)
    nlist = int(np.sqrt(len(data)))   # rule of thumb: about sqrt(N) clusters
    benchmark("Flat (exact)", faiss.IndexFlatIP(384), data, qs, truth, show_recall=show_recall)
    for nprobe in (1, 8):
        ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(384), 384, nlist, faiss.METRIC_INNER_PRODUCT)
        ivf.nprobe = nprobe            # how many clusters to search at query time
        benchmark(f"IVF nlist={nlist} nprobe={nprobe}", ivf, data, qs, truth, train=True, show_recall=show_recall)
    hnsw = faiss.IndexHNSWFlat(384, 32, faiss.METRIC_INNER_PRODUCT)  # 32 links per node
    benchmark("HNSW M=32", hnsw, data, qs, truth, show_recall=show_recall)


compare(vectors, queries, "our real chunks")

# Synthetic large set: 40 noisy copies of each real vector (~19.5k), re-normalised.
# Used for SPEED only: each vector has 40 near-identical copies, so "the true top-4"
# is an arbitrary pick among ties and recall would be meaningless here.
big = np.repeat(vectors, 40, axis=0) + rng.normal(0, 0.02, (len(vectors) * 40, 384)).astype("float32")
big /= np.linalg.norm(big, axis=1, keepdims=True)
compare(big, queries, "synthetic set (speed only)", show_recall=False)
