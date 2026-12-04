"""Path composition over the API graph: retrieval baselines for ToolDial.

The official split is pair-disjoint (no test source->target pair appears in training),
so a memory of stored workflows cannot help. The task is therefore: given a user
request, retrieve the APIs AND their order as a path through the dependency graph.

Retrievers (each ranks the catalogue for a query):
  tfidf       TF-IDF cosine over API text (name + description + parameter names)
  bm25        Okapi BM25 over the same text (implemented here; no extra dependency)
  dense       sentence-transformers cosine, if the package is installed; else skipped
  tooldial    ToolDial's own retriever output recorded in the dialogue
              (`retriever_status.retrieved_api` at the retriever_call turn)

Path composition, two modes (both reported):
  symmetric     score every graph edge (s, t) among the top-K text candidates by
                sim(q, s) + sim(q, t) + lambda * log P(t | s)
  target-first  treat each top-K text candidate as the TARGET; the source is drawn from
                the graph's predecessors of that target, text-ranked or not:
                sim(q, t) + lambda * log P(t | s) + mu * sim(q, s)
                The user describes the goal; the graph supplies the dependency.

Path composition (sequence-aware):
  For a retriever's top-K candidates, score every ordered pair (s, t) that is a graph
  edge by  sim(q, s) + sim(q, t) + lambda * log P(t | s),  where P is the Markov
  transition matrix over the graph (edge-similarity weighted). Rank pairs; the top pair
  is the predicted workflow.

Metrics per dialogue (gold = the dialogue's source and target):
  recall@k         fraction of {source, target} in the top-k APIs
  pair@k           both source and target in the top-k
  path_exact@k     the top-ranked composed path equals (source, target)
  path_valid@k     the top-ranked composed path is a graph edge (always true by
                   construction here; reported so the metric exists for future methods
                   that compose without the graph)

Usage (from inside final_code_submission/):
    python code/tooldial_retrieval.py --graph-dir output/graph --max-dialogues 300
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


# --------------------------------------------------------------------------
# Catalogue + queries
# --------------------------------------------------------------------------

def api_text(api: dict) -> str:
    parts = [api.get("full_name", "").replace("|", " "), api.get("description", "") or ""]
    for p in api.get("required_parameters", []) + api.get("optional_parameters", []):
        parts.append(str(p.get("name", "")))
        parts.append(str(p.get("description", "") or ""))
    for c in api.get("output_components", []):
        parts.append(str(c.get("name", "")))
    return " ".join(parts)


def query_text(item: dict, mode: str) -> str:
    """mode 'first': the opening user utterance. mode 'until_retriever': all user text
    up to and including the turn before the system's retriever_call."""
    out = []
    for turn in item.get("dialogue", []):
        if "User" in turn:
            out.append(str(turn["User"].get("message", "")))
            if mode == "first":
                break
        elif "System" in turn and mode == "until_retriever" and turn["System"].get("action") == "retriever_call":
            break
    return " ".join(out)


def tooldial_retrieved(item: dict) -> list[str]:
    """ToolDial's own retriever output, ranked, from the first retriever_call turn."""
    for turn in item.get("dialogue", []):
        sys_ = turn.get("System")
        if isinstance(sys_, dict) and sys_.get("action") == "retriever_call":
            rs = sys_.get("retriever_status", {})
            r = rs.get("retrieved_api") if isinstance(rs, dict) else None
            if isinstance(r, dict):
                return [k for k, _ in sorted(r.items(), key=lambda kv: -float(kv[1]))]
            if isinstance(r, list):
                return [str(x) for x in r]
    return []


# --------------------------------------------------------------------------
# Retrievers: each returns a (n_queries, n_apis) score matrix
# --------------------------------------------------------------------------

def tfidf_scores(queries: Sequence[str], docs: Sequence[str]) -> np.ndarray:
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    D = vec.fit_transform(docs)
    Q = vec.transform(queries)
    return (Q @ D.T).toarray()


class BM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.toks = [tokens(d) for d in docs]
        self.dl = np.array([len(t) for t in self.toks], dtype=float)
        self.avgdl = float(self.dl.mean()) if len(self.dl) else 1.0
        df = Counter()
        for t in self.toks:
            df.update(set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    def score(self, query: str) -> np.ndarray:
        q = tokens(query)
        out = np.zeros(len(self.toks))
        for i, tf in enumerate(self.tf):
            denom_norm = self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
            s = 0.0
            for w in q:
                f = tf.get(w, 0)
                if f:
                    s += self.idf.get(w, 0.0) * f * (self.k1 + 1) / (f + denom_norm)
            out[i] = s
        return out


def bm25_scores(queries: Sequence[str], docs: Sequence[str]) -> np.ndarray:
    bm = BM25(docs)
    return np.vstack([bm.score(q) for q in queries])


def dense_scores(queries: Sequence[str], docs: Sequence[str]) -> np.ndarray | None:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    import os
    model = SentenceTransformer(os.environ.get("TOOLDIAL_ENCODER", "sentence-transformers/all-MiniLM-L6-v2"))
    D = model.encode(list(docs), normalize_embeddings=True, batch_size=256, show_progress_bar=False)
    Q = model.encode(list(queries), normalize_embeddings=True, batch_size=256, show_progress_bar=False)
    return Q @ D.T


# --------------------------------------------------------------------------
# Graph prior + path composition
# --------------------------------------------------------------------------

class Graph:
    def __init__(self, graph_dir: Path):
        self.nodes = json.loads((graph_dir / "used_api.json").read_text())
        self.idx = {n: i for i, n in enumerate(self.nodes)}
        self.adj = np.load(graph_dir / "normal_graph.npy").astype(float)
        w = np.zeros_like(self.adj)
        for row in json.loads((graph_dir / "all_edge_list_graph.json").read_text()):
            s, t = self.idx.get(row["source"]), self.idx.get(row["target"])
            if s is not None and t is not None:
                w[s, t] = max(e.get("keyword_similarity", 0.0) for e in row["edges"])
        base = np.where(self.adj > 0, w, 0.0)
        rs = base.sum(1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.P = np.where(rs > 0, base / rs, 0.0)

        self.preds = {n: [self.nodes[i] for i in np.flatnonzero(self.adj[:, j])] for j, n in enumerate(self.nodes)}

    def has_edge(self, s: str, t: str) -> bool:
        i, j = self.idx.get(s), self.idx.get(t)
        return i is not None and j is not None and self.adj[i, j] > 0

    def logp(self, s: str, t: str) -> float:
        i, j = self.idx.get(s), self.idx.get(t)
        if i is None or j is None or self.P[i, j] <= 0:
            return -np.inf
        return float(np.log(self.P[i, j]))


def compose_paths(api_names: Sequence[str], scores: np.ndarray, graph: Graph,
                  top_k: int, lam: float) -> list[tuple[str, str, float]]:
    """Rank ordered (s, t) graph edges among the top-k candidates."""
    order = np.argsort(-scores)[:top_k]
    cand = [(api_names[i], float(scores[i])) for i in order]
    out = []
    for s, ss in cand:
        for t, st in cand:
            if s == t:
                continue
            lp = graph.logp(s, t)
            if lp == -np.inf:
                continue
            out.append((s, t, ss + st + lam * lp))
    out.sort(key=lambda x: -x[2])
    return out


def compose_target_first(api_names: Sequence[str], scores: np.ndarray, graph: Graph,
                         top_k: int, lam: float, mu: float) -> list[tuple[str, str, float]]:
    """Target-first: the user describes the goal, the graph supplies the dependency.

    For each of the top-k text candidates treated as the TARGET t, every graph
    predecessor s of t is a candidate source, whether or not text retrieval ranked it:
        score(s, t) = sim(q, t) + lam * log P(t | s) + mu * sim(q, s)
    mu = 0 ignores text evidence for the source entirely.
    """
    name_to_idx = {n: i for i, n in enumerate(api_names)}
    order = np.argsort(-scores)[:top_k]
    out = []
    for i in order:
        t, st = api_names[i], float(scores[i])
        for s_ in graph.preds.get(t, []):
            ss = float(scores[name_to_idx[s_]]) if s_ in name_to_idx else 0.0
            out.append((s_, t, st + lam * graph.logp(s_, t) + mu * ss))
    out.sort(key=lambda x: -x[2])
    return out


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def evaluate(name: str, score_rows: list[np.ndarray] | None, ranked_lists: list[list[str]] | None,
             api_names: Sequence[str], gold: list[tuple[str, str]], graph: Graph,
             ks: Sequence[int], top_k_compose: int, lam: float, mu: float = 0.0) -> dict:
    name_to_idx = {n: i for i, n in enumerate(api_names)}
    res = {"method": name, "n": len(gold)}
    hits = {k: {"recall": 0.0, "src": 0, "tgt": 0, "pair": 0, "path_exact": 0, "path_valid": 0, "composed": 0,
                "tf_exact": 0, "tf_composed": 0} for k in ks}
    for q, (src, tgt) in enumerate(gold):
        if score_rows is not None:
            sc = score_rows[q]
            ranked = [api_names[i] for i in np.argsort(-sc)]
        else:
            ranked = ranked_lists[q]
            sc = np.full(len(api_names), -1e9)
            for r, n in enumerate(ranked):
                if n in name_to_idx:
                    sc[name_to_idx[n]] = -r
        for k in ks:
            top = set(ranked[:k])
            hits[k]["recall"] += ((src in top) + (tgt in top)) / 2
            hits[k]["src"] += int(src in top)
            hits[k]["tgt"] += int(tgt in top)
            hits[k]["pair"] += int(src in top and tgt in top)
        paths = compose_paths(api_names, sc, graph, top_k_compose, lam)
        if paths:
            s, t, _ = paths[0]
            for k in ks:
                hits[k]["composed"] += 1
                hits[k]["path_exact"] += int((s, t) == (src, tgt))
                hits[k]["path_valid"] += int(graph.has_edge(s, t))
        tf = compose_target_first(api_names, sc, graph, top_k_compose, lam, mu)
        if tf:
            s, t, _ = tf[0]
            for k in ks:
                hits[k]["tf_composed"] += 1
                hits[k]["tf_exact"] += int((s, t) == (src, tgt))
    n = len(gold)
    for k in ks:
        res[f"recall@{k}"] = round(hits[k]["recall"] / n, 4)
        res[f"src@{k}"] = round(hits[k]["src"] / n, 4)
        res[f"tgt@{k}"] = round(hits[k]["tgt"] / n, 4)
        res[f"pair@{k}"] = round(hits[k]["pair"] / n, 4)
    res[f"path_exact(top{top_k_compose})"] = round(hits[ks[0]]["path_exact"] / n, 4)
    res[f"target_first_exact(top{top_k_compose})"] = round(hits[ks[0]]["tf_exact"] / n, 4)
    res[f"path_valid(top{top_k_compose})"] = round(hits[ks[0]]["path_valid"] / max(hits[ks[0]]["composed"], 1), 4)
    res["composed_any"] = round(hits[ks[0]]["composed"] / n, 4)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--api-metadata", type=Path, default=Path("data/github/after_coor_before_emb.json"))
    p.add_argument("--data-dir", type=Path, default=Path("data/drive/dialogues"))
    p.add_argument("--graph-dir", type=Path, default=Path("output/graph"))
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--max-dialogues", type=int, default=None)
    p.add_argument("--query", default="first", choices=["first", "until_retriever"])
    p.add_argument("--ks", type=int, nargs="*", default=[1, 5, 10, 20])
    p.add_argument("--compose-top", type=int, default=20, help="candidates fed to path composition")
    p.add_argument("--lam", type=float, default=0.5, help="weight on log P(t|s) in path scoring")
    p.add_argument("--mu", type=float, default=0.0, help="target-first: weight on text sim of the source (0 = graph only)")
    p.add_argument("--catalogue", default="graph", choices=["graph", "all"],
                   help="rank only APIs in the graph (982) or the whole catalogue (4,474)")
    p.add_argument("--out", type=Path, default=Path("output/retrieval_results.json"))
    args = p.parse_args(argv)

    apis = json.loads(args.api_metadata.read_text())
    graph = Graph(args.graph_dir)
    if args.catalogue == "graph":
        apis = [a for a in apis if a["full_name"] in graph.idx]
    api_names = [a["full_name"] for a in apis]
    docs = [api_text(a) for a in apis]

    items = json.loads((args.data_dir / f"{args.split}.json").read_text())
    items = [it for it in items if it.get("source") and it.get("target")]
    if args.max_dialogues:
        items = items[:args.max_dialogues]
    gold = [(it["source"], it["target"]) for it in items]
    queries = [query_text(it, args.query) for it in items]
    in_cat = sum(s in graph.idx and t in graph.idx for s, t in gold)
    print(f"catalogue={len(apis)} APIs   dialogues={len(items)} ({args.split}, query={args.query})   "
          f"gold pairs with both endpoints in graph: {in_cat}/{len(gold)}")

    results = []
    print("\nretrievers")
    S = tfidf_scores(queries, docs); results.append(evaluate("tfidf", list(S), None, api_names, gold, graph, args.ks, args.compose_top, args.lam, args.mu))
    S = bm25_scores(queries, docs); results.append(evaluate("bm25", list(S), None, api_names, gold, graph, args.ks, args.compose_top, args.lam, args.mu))
    S = dense_scores(queries, docs)
    if S is None:
        print("  dense: sentence-transformers not installed; skipped")
    else:
        results.append(evaluate("dense", list(S), None, api_names, gold, graph, args.ks, args.compose_top, args.lam, args.mu))
    ranked = [tooldial_retrieved(it) for it in items]
    if any(ranked):
        results.append(evaluate("tooldial_retriever", None, ranked, api_names, gold, graph, args.ks, args.compose_top, args.lam, args.mu))

    k_show = [k for k in args.ks if k in (1, 5, 20)] or args.ks[:2]
    cols = ["method"] + [f"src@{k}" for k in k_show] + [f"tgt@{k}" for k in k_show] + [f"pair@{k}" for k in k_show] + \
           [f"path_exact(top{args.compose_top})", f"target_first_exact(top{args.compose_top})"]
    print("\n" + "".join(f"{c:>24}" for c in cols))
    for r in results:
        print("".join(f"{str(r.get(c, '')):>24}" for c in cols))
    print("\n(src@k / tgt@k = recall of the source / target API alone; path_exact = symmetric composition over "
          "top-k text candidates; target_first_exact = target from text, source from the graph's predecessors)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"settings": {k: str(v) for k, v in vars(args).items()}, "results": results}, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
