#!/usr/bin/env python3
"""Extend the retrieval results to new datasets.

The existing scripts read three things: an API catalogue in ToolDial's metadata format,
dialogues with `source` / `target` and two `retriever_call` turns, and a graph directory.
This script produces the first two for a new dataset and adds a chain-level evaluation,
so the measured pipeline (graph filter + joint decoding, fine-tuned encoder) runs on the
new data without touching the other scripts.

Steps (run from the folder that holds code/, data/, output/):

  1. convert       new dataset -> data/ext/<name>/apis.json + dialogues/{train,val,test}.json
       python code/tooldial_extend.py convert-apibank --src <path to api-bank repo> --out data/ext/apibank
       python code/tooldial_extend.py convert-toolsandbox --src <path to ToolSandbox repo> --out data/ext/toolsandbox
       python code/tooldial_extend.py convert-unified --src my.jsonl --apis my_apis.json --out data/ext/<name>
  2. graph         python code/tooldial_graph.py --api-metadata data/ext/apibank/apis.json \
                       --out-dir output/ext/apibank/graph --subset none.json --backend sentence-transformers \
                       --eval-dialogues data/ext/apibank/dialogues/test.json
                   `--backend sentence-transformers` is required: the default "auto" picks ToolDial's
                   precomputed embedding files, which only match ToolDial's own catalogue.
                   Read `recall_over_all_pairs` in the output: it says how many of the dataset's real
                   dependencies the map found (the transfer test). If it is low, add `--calibrate 25`.
  3. retrieve      fill the retriever lists the other scripts expect (our own retriever: TF-IDF+BM25,
                   or a dense encoder when TOOLDIAL_ENCODER is set)
       python code/tooldial_extend.py retrieve --api-metadata data/ext/apibank/apis.json \
                       --data-dir data/ext/apibank/dialogues
  4. evaluate      the measured pipeline on the new data, with chain-level bootstrap intervals
       python code/tooldial_extend.py evaluate --api-metadata data/ext/apibank/apis.json \
                       --data-dir data/ext/apibank/dialogues --graph-dir output/ext/apibank/graph \
                       --out output/ext/apibank/eval.json
     (tooldial_source.py and tooldial_finetune.py also run on the same three paths.)
  5. bag (optional)  bootstrap-aggregated fine-tuning: B encoders trained on resampled training chains,
                   ranked by their averaged scores. Needs a train split (--train-frac on convert).
       python code/tooldial_extend.py bag --api-metadata ... --data-dir ... --graph-dir ... --bags 5 -- --epochs 2
       TOOLDIAL_ENCODER=$(cat output/bag/ensemble.txt) python code/tooldial_extend.py retrieve ... && ... evaluate ...

Unified intermediate format (JSONL, one dialogue per line), for datasets without a converter here:
  {"id": "...", "turns": [{"role": "user", "text": "..."}, {"role": "assistant", "text": "..."},
                           {"role": "api", "name": "GetUserToken", "args": {...}, "output": ...}, ...]}
  plus an API file: [{"name": "...", "description": "...", "inputs": {p: {"description": ...}},
                      "outputs": {o: {"description": ...}}}, ...]
A dependency is detected when a value in one call's output reappears among a later call's
arguments; each such (source, target) pair becomes one ToolDial-style dialogue.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tooldial_retrieval import BM25, Graph, api_text, dense_scores, tfidf_scores  # noqa: E402

norm = lambda s: re.sub(r"[^a-zA-Z0-9]", "", str(s)).lower()


# --------------------------------------------------------------------------
# 1a. API-Bank -> unified
# --------------------------------------------------------------------------

def humanise(name: str) -> str:
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ")
    return s.lower().strip()


def apibank_apis(repo: Path) -> list[dict]:
    """Parse the API classes (description, input_parameters, output_parameters) with `ast`,
    without importing the dataset's code."""
    out = []
    for f in sorted(glob.glob(str(repo / "apis" / "*.py"))) + sorted(glob.glob(str(repo / "lv3_apis" / "*.py"))):
        tree = ast.parse(Path(f).read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            attrs = {}
            for st in node.body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    try:
                        attrs[st.targets[0].id] = ast.literal_eval(st.value)
                    except Exception:
                        pass
            if "description" not in attrs:
                continue
            out.append({"name": node.name, "description": str(attrs.get("description", "")),
                        "inputs": attrs.get("input_parameters", {}) or {},
                        "outputs": attrs.get("output_parameters", {}) or {}})
    seen, uniq = set(), []
    for a in out:
        if a["name"] not in seen:
            seen.add(a["name"]); uniq.append(a)
    return uniq


def apibank_dialogues(repo: Path) -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(repo / "lv1-lv2-samples" / "*" / "*.jsonl"))):
        turns = []
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            t = json.loads(line)
            if t["role"] == "API":
                res = t.get("result") or {}
                turns.append({"role": "api", "name": t["api_name"], "args": t.get("param_dict") or {},
                              "output": res.get("output") if isinstance(res, dict) else res})
            else:
                turns.append({"role": "user" if t["role"] == "User" else "assistant", "text": t.get("text", "")})
        out.append({"id": Path(f).stem, "turns": turns})
    return out


# --------------------------------------------------------------------------
# 1a'. ToolSandbox (apple/ToolSandbox) -> unified
# --------------------------------------------------------------------------
# ToolSandbox ships no dialogue file: each scenario is a Python object with the user's
# opening message, the tools allowed, and "milestones" (the expected tool calls). A tool
# argument that must come from an earlier call's result is marked with
# `tool_trace_dependant_similarity(..., extractor=...)` and `reference_milestone_node_index`,
# which gives the dependency (source -> target, fed argument) explicitly. Everything is
# read with `ast`, nothing from the repo is imported.

def _const_str(node) -> str:
    """Concatenation of string constants in an expression; names (USER_INSTRUCTION) drop out."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _const_str(node.left) + _const_str(node.right)
    if isinstance(node, ast.JoinedStr):
        return "".join(_const_str(v) for v in node.values if isinstance(v, ast.Constant))
    return ""


def _literal(node):
    """Tolerant literal: constants and containers of them; anything else -> '<expr>'."""
    try:
        return ast.literal_eval(node)
    except Exception:
        pass
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values) if k is not None}
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_literal(e) for e in node.elts]
    return "<expr>"


def _kw(call: ast.Call, name: str):
    return next((k.value for k in call.keywords if k.arg == name), None)


def _call_name(node) -> str:
    f = node.func if isinstance(node, ast.Call) else node
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")


def _docstring_sections(doc: str) -> tuple[str, dict[str, str], str]:
    desc, args, ret, mode, cur = [], {}, [], "desc", None
    for raw in (doc or "").splitlines():
        line = raw.strip()
        if line.startswith("Args:"):
            mode = "args"; continue
        if line.startswith("Returns:"):
            mode = "ret"; continue
        if line.startswith(("Raises:", "Examples:", "Note:")):
            mode = "other"; continue
        if mode == "desc" and line:
            desc.append(line)
        elif mode == "args":
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$", line)
            if m:
                cur = m.group(1); args[cur] = m.group(2).strip()
            elif cur and line:
                args[cur] += " " + line
        elif mode == "ret" and line:
            ret.append(line)
    return " ".join(desc), args, " ".join(ret)


def toolsandbox_tools(repo: Path) -> list[dict]:
    tools = []
    for f in sorted(glob.glob(str(repo / "tool_sandbox" / "tools" / "*.py"))):
        src = Path(f).read_text(encoding="utf-8"); tree = ast.parse(src)
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if not any(_call_name(d) == "register_as_tool" for d in node.decorator_list):
                continue
            desc, arg_docs, ret_doc = _docstring_sections(ast.get_docstring(node) or "")
            inputs = {a.arg: {"description": arg_docs.get(a.arg, humanise(a.arg))} for a in node.args.args}
            ret_src = ast.get_source_segment(src, node.returns) if node.returns else ""
            keys = re.findall(r"Literal\[([^\]]*)\]", ret_src or "")
            names = re.findall(r"[\"']([A-Za-z0-9_]+)[\"']", keys[0]) if keys else []
            if not names:
                stem = re.sub(r"^(get|search|query|find|list|fetch|retrieve)_", "", node.name)
                names = [stem]
            outputs = {n: {"description": ret_doc or humanise(n)} for n in names}
            tools.append({"name": node.name, "description": desc, "inputs": inputs, "outputs": outputs})
    return tools


def _extractor_keys(repo: Path) -> dict[str, list[str]]:
    """extractor function name -> the argument names it fills (keys of the dicts it returns)."""
    out = {}
    f = repo / "tool_sandbox" / "common" / "tool_trace_extractors.py"
    if not f.exists():
        return out
    tree = ast.parse(f.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            keys = []
            for d in ast.walk(node):
                if isinstance(d, ast.Dict):
                    keys += [k.value for k in d.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
            out[node.name] = sorted(set(keys))
    return out


def toolsandbox_scenarios(repo: Path) -> list[dict]:
    """Each ScenarioExtension -> unified dialogue with explicit `dependencies`."""
    ext_keys = _extractor_keys(repo)
    dialogues = []
    for f in sorted(glob.glob(str(repo / "tool_sandbox" / "scenarios" / "*_scenarios.py"))):
        if Path(f).name == "base_scenarios.py":
            continue
        tree = ast.parse(Path(f).read_text(encoding="utf-8"))
        for call in ast.walk(tree):
            if not (isinstance(call, ast.Call) and _call_name(call) == "ScenarioExtension"):
                continue
            name = _literal(_kw(call, "name")) if _kw(call, "name") is not None else "scenario"
            request, persona = "", ""
            msgs = _kw(call, "messages")
            for m in (msgs.elts if isinstance(msgs, (ast.List, ast.Tuple)) else []):
                if not isinstance(m, ast.Dict):
                    continue
                d = {(_literal(k)): v for k, v in zip(m.keys, m.values) if k is not None}
                sender = _call_name(d.get("sender")) if d.get("sender") is not None else ""
                sender = getattr(d.get("sender"), "attr", sender)
                text = _const_str(d.get("content")) if d.get("content") is not None else ""
                if sender == "USER" and not request:
                    request = text.strip()
                elif sender == "SYSTEM":
                    persona = text.strip()
            allow = _literal(_kw(call, "tool_allow_list")) if _kw(call, "tool_allow_list") is not None else []
            # milestones -> ordered tool calls (+ explicit dependencies)
            tool_by_ms, deps = {}, []
            ms = _kw(call, "milestones")
            for idx, mnode in enumerate(ms.elts if isinstance(ms, (ast.List, ast.Tuple)) else []):
                for sc in ast.walk(mnode):
                    if not (isinstance(sc, ast.Call) and _call_name(sc) == "SnapshotConstraint"):
                        continue
                    for inner in ast.walk(sc):
                        if isinstance(inner, ast.Call) and _call_name(inner) == "dumps" and inner.args:
                            lit = _literal(inner.args[0])
                            cands = lit if isinstance(lit, list) else [lit]
                            for c in cands:
                                if isinstance(c, dict) and "tool_name" in c:
                                    tool_by_ms.setdefault(idx, (c["tool_name"], c.get("arguments") or {}))
                                    break
                    names_in = {n.id for n in ast.walk(sc) if isinstance(n, ast.Name)}
                    ref = _kw(sc, "reference_milestone_node_index")
                    if "tool_trace_dependant_similarity" in names_in and isinstance(ref, ast.Constant):
                        extractor = next((n for n in names_in if n.endswith("_extractor")), None)
                        deps.append((int(ref.value), idx, ext_keys.get(extractor, [])))
            order = sorted(tool_by_ms)
            turns = [{"role": "user", "text": request}]
            if persona:
                turns.append({"role": "user", "text": persona, "synthetic": True})
            pos = {}
            for idx in order:
                tname, targs = tool_by_ms[idx]
                pos[idx] = len(turns)
                turns.append({"role": "api", "name": tname, "args": targs if isinstance(targs, dict) else {}, "output": None})
            explicit = [[pos[s], pos[t], fed] for s, t, fed in deps if s in pos and t in pos and tool_by_ms[s][0] != tool_by_ms[t][0]]
            dialogues.append({"id": f"{Path(f).stem}:{name}", "turns": turns, "dependencies": explicit,
                              "tool_allow_list": allow if isinstance(allow, list) else []})
    return dialogues


# --------------------------------------------------------------------------
# 1b. unified -> ToolDial format
# --------------------------------------------------------------------------

def to_metadata(apis: Sequence[dict]) -> list[dict]:
    """ToolDial metadata: full_name, description, required_parameters, optional_parameters,
    output_components; each field with name / description / object_ad / object_long, which is
    what tooldial_graph.py's row/column construction and tooldial_retrieval.api_text read."""
    meta = []
    for a in apis:
        def fields(d):
            return [{"name": k, "description": str((v or {}).get("description", "")) if isinstance(v, dict) else str(v),
                     "object_ad": humanise(k),
                     "object_long": (str((v or {}).get("description", "")) if isinstance(v, dict) else str(v)) or humanise(k)}
                    for k, v in (d or {}).items()]
        meta.append({"full_name": a["name"], "description": a.get("description", ""),
                     "required_parameters": fields(a.get("inputs")), "optional_parameters": [],
                     "output_components": fields(a.get("outputs"))})
    return meta


def _values(v, acc: set):
    if isinstance(v, dict):
        for x in v.values(): _values(x, acc)
    elif isinstance(v, list):
        for x in v: _values(x, acc)
    elif v is not None:
        s = str(v).strip()
        if len(s) >= 4 and not s.isdigit():
            acc.add(s)


def dependencies(turns: Sequence[dict]) -> list[tuple[int, int, set[str]]]:
    """(source turn index, target turn index, target params fed by the source's output)."""
    calls = [(i, t) for i, t in enumerate(turns) if t["role"] == "api"]
    deps = []
    for a, (i, src) in enumerate(calls):
        out_vals: set[str] = set(); _values(src.get("output"), out_vals)
        if not out_vals:
            continue
        for j, tgt in calls[a + 1:]:
            if tgt["name"] == src["name"]:
                continue
            fed = {norm(k) for k, v in (tgt.get("args") or {}).items() if str(v).strip() in out_vals}
            if fed:
                deps.append((i, j, fed))
    return deps


def user_text(turns, lo, hi) -> str:
    return " ".join(t["text"] for k, t in enumerate(turns) if lo < k < hi and t["role"] == "user").strip()


def _followup(turns, lo, hi) -> tuple[str, bool]:
    """Follow-up text and whether it is a real user turn (False when it is a synthetic
    stand-in such as ToolSandbox's persona instruction)."""
    real = [t for k, t in enumerate(turns) if lo < k < hi and t["role"] == "user" and not t.get("synthetic")]
    if real:
        return " ".join(t["text"] for t in real).strip(), True
    synth = [t for k, t in enumerate(turns) if lo < k < hi and t["role"] == "user" and t.get("synthetic")]
    return " ".join(t["text"] for t in synth).strip(), False


def to_tooldial_items(dialogues: Sequence[dict], dataset: str) -> tuple[list[dict], dict]:
    """One ToolDial-style dialogue per detected (source -> target) dependency, laid out as the
    other scripts expect: User request, retriever_call (target), request turn carrying the
    missing parameters, User follow-up, retriever_call (source). Retriever lists are filled
    later by `retrieve`."""
    items, stats = [], Counter()
    for d in dialogues:
        turns = d["turns"]
        first_user = next((k for k, t in enumerate(turns) if t["role"] == "user"), None)
        if first_user is None:
            stats["no_user_turn"] += 1; continue
        request = turns[first_user]["text"]
        if d.get("dependencies"):                     # explicit (ToolSandbox): [[src_turn, tgt_turn, [fed params]]]
            deps = [(i, j, {norm(x) for x in fed}) for i, j, fed in d["dependencies"]]
        else:                                          # detected from values (API-Bank and most logs)
            deps = dependencies(turns)
        stats["dialogues"] += 1
        stats["dialogues_with_dependency"] += bool(deps)
        for (i, j, fed) in deps:
            src, tgt = turns[i]["name"], turns[j]["name"]
            follow, real = _followup(turns, first_user, i)
            if not follow:
                stats["no_followup_text"] += 1
            elif not real:
                stats["synthetic_followup"] += 1
            args_j = turns[j].get("args") or {}
            req_params = {k: ("" if norm(k) in fed else str(v)) for k, v in args_j.items()}
            for x in fed:                              # fed params absent from the recorded args still count as missing
                if x not in {norm(k) for k in args_j}:
                    req_params[x] = ""
            items.append({
                "dataset": dataset, "origin_id": d["id"], "source": src, "target": tgt,
                "chain": [t["name"] for t in turns if t["role"] == "api"],
                "dialogue": [
                    {"User": {"message": request}},
                    {"System": {"action": "retriever_call", "retriever_status": {"retrieved_api": {}}}},
                    {"System": {"action": "request", "dialogue_state": {"api_status": {"api_name": tgt, "required_parameters": req_params}}}},
                    {"User": {"message": follow or request}},
                    {"System": {"action": "retriever_call", "retriever_status": {"retrieved_api": {}}}},
                ],
                "followup_present": bool(follow) and real,
            })
            stats["pair_instances"] += 1
    stats["distinct_pairs"] = len({(it["source"], it["target"]) for it in items})
    stats["distinct_chains"] = len({tuple(it["chain"]) for it in items})
    return items, dict(stats)


def split_by_pair(items: list[dict], train_frac: float, val_frac: float, seed: int) -> dict[str, list[dict]]:
    """Pair-disjoint split, as in ToolDial: no (source, target) pair appears in two splits.
    With train_frac = 0 everything is a test set, which is the zero-shot transfer setting."""
    pairs = sorted({(it["source"], it["target"]) for it in items})
    rnd = random.Random(seed); rnd.shuffle(pairs)
    n_tr, n_va = int(len(pairs) * train_frac), int(len(pairs) * val_frac)
    where = {p: "train" for p in pairs[:n_tr]}
    where.update({p: "val" for p in pairs[n_tr:n_tr + n_va]})
    where.update({p: "test" for p in pairs[n_tr + n_va:]})
    out = {"train": [], "val": [], "test": []}
    for it in items:
        out[where[(it["source"], it["target"])]].append(it)
    return out


def write_dataset(apis: list[dict], dialogues: list[dict], out: Path, name: str, train_frac: float, val_frac: float, seed: int) -> None:
    out.mkdir(parents=True, exist_ok=True); (out / "dialogues").mkdir(exist_ok=True)
    meta = to_metadata(apis)
    (out / "apis.json").write_text(json.dumps(meta, indent=1))
    items, stats = to_tooldial_items(dialogues, name)
    splits = split_by_pair(items, train_frac, val_frac, seed)
    for k, v in splits.items():
        (out / "dialogues" / f"{k}.json").write_text(json.dumps(v, indent=1))
    stats.update({"apis_in_catalogue": len(meta), "split_sizes": {k: len(v) for k, v in splits.items()},
                  "chain_length_hist": dict(sorted(Counter(len(it["chain"]) for it in items).items())),
                  "top_dependency_pairs": Counter((it["source"], it["target"]) for it in items).most_common(10)})
    (out / "stats.json").write_text(json.dumps(stats, indent=1, default=str))
    print(json.dumps(stats, indent=1, default=str))
    print(f"wrote {out}/apis.json and {out}/dialogues/{{train,val,test}}.json")


# --------------------------------------------------------------------------
# 3. retrieve: fill retriever lists with our own retriever
# --------------------------------------------------------------------------

def _z(m: np.ndarray) -> np.ndarray:
    return (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-9)


def rank_matrix(queries: Sequence[str], docs: Sequence[str]) -> tuple[np.ndarray, str]:
    """Score matrix (queries x APIs). TOOLDIAL_ENCODER may name one encoder, or several
    separated by commas: then each encoder's scores are z-scored per query and averaged
    (a bagged ensemble; see `bag`). Without an encoder: TF-IDF + BM25."""
    spec = os.environ.get("TOOLDIAL_ENCODER", "").strip()
    if not spec:                                   # empty value = default model, not a model named ""
        os.environ.pop("TOOLDIAL_ENCODER", None)
    paths = [p.strip() for p in spec.split(",") if p.strip()]
    if len(paths) > 1:
        mats = []
        for p_ in paths:
            os.environ["TOOLDIAL_ENCODER"] = p_
            m = dense_scores(queries, docs)
            if m is not None:
                mats.append(_z(m))
        os.environ["TOOLDIAL_ENCODER"] = spec
        if mats:
            return np.mean(mats, axis=0), f"ensemble of {len(mats)} encoders"
    dense = dense_scores(queries, docs) if spec or _has_st() else None
    if dense is not None:
        return dense, "dense:" + (spec or "all-MiniLM-L6-v2")
    tf = tfidf_scores(queries, docs); bm = np.vstack([BM25(docs).score(q) for q in queries])
    return _z(tf) + _z(bm), "tfidf+bm25"


# --------------------------------------------------------------------------
# 3b. bag: bootstrap-aggregated fine-tuning
# --------------------------------------------------------------------------
# Resample the training *chains* with replacement B times, fine-tune one encoder per
# resample with tooldial_finetune.py (same triples recipe), and rank with the average of
# their scores. Averaging B rankers trained on different resamples lowers the variance of
# the ranking, which is the failure mode of a small training set; it adds no new
# information, so expect a modest, stable gain rather than a jump.

def bag(api_metadata: Path, data_dir: Path, graph_dir: Path, out_dir: Path, bags: int, seed: int,
        extra: list[str]) -> list[str]:
    import shutil
    import tooldial_finetune
    train = json.loads((data_dir / "train.json").read_text())
    by_pair = defaultdict(list)
    for it in train:
        by_pair[(it["source"], it["target"])].append(it)
    pairs = sorted(by_pair)
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    encoders = []
    for b in range(bags):
        picked = [pairs[rng.randrange(len(pairs))] for _ in pairs]          # chains, with replacement
        resampled = [it for p in picked for it in by_pair[p]]
        tmp = out_dir / f"data_bag{b}"; tmp.mkdir(exist_ok=True)
        (tmp / "train.json").write_text(json.dumps(resampled))
        for s in ("val", "test"):
            if (data_dir / f"{s}.json").exists():
                shutil.copy(data_dir / f"{s}.json", tmp / f"{s}.json")
        enc = out_dir / f"encoder_bag{b}"
        print(f"\n=== bag {b}: {len(set(picked))} distinct chains, {len(resampled)} dialogues ===")
        tooldial_finetune.main(["--api-metadata", str(api_metadata), "--data-dir", str(tmp), "--graph-dir", str(graph_dir),
                                "--out-dir", str(enc), "--seed", str(seed + b),
                                "--results", str(out_dir / f"finetune_bag{b}.json"), *extra])
        encoders.append(str(enc))
    (out_dir / "ensemble.txt").write_text(",".join(encoders))
    print(f"\nensemble spec written to {out_dir}/ensemble.txt ; use it as\n"
          f"  TOOLDIAL_ENCODER=$(cat {out_dir}/ensemble.txt) python code/tooldial_extend.py retrieve ... ; evaluate ...")
    return encoders


def _has_st() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def locate(item: dict):
    """Find the turns the pipeline needs, in either layout (our converter's or ToolDial's own):
    first user message, the two retriever_call turns (target, then source), the user text between
    them (the follow-up), and the target's missing parameters at the `request` turn.
    Returns None when the dialogue has no second retriever call (single-step dialogues)."""
    turns = item.get("dialogue", [])
    users = [(k, t["User"].get("message", "")) for k, t in enumerate(turns) if "User" in t]
    rcs = [(k, t["System"]) for k, t in enumerate(turns) if "System" in t and t["System"].get("action") == "retriever_call"]
    if not users or len(rcs) < 2:
        return None
    (k1, tgt_turn), (k2, src_turn) = rcs[0], rcs[1]
    q1 = users[0][1]
    q2 = " ".join(m for k, m in users if k1 < k < k2).strip() or q1
    missing = set()
    for t in turns:
        sy = t.get("System", {})
        st = (sy.get("dialogue_state") or {}).get("api_status") or {}
        if sy.get("action") == "request" and st.get("api_name") == item.get("target"):
            missing = {norm(k) for k, v in (st.get("required_parameters") or {}).items() if v in ("", None)}
    return q1, q2, tgt_turn, src_turn, missing


def ranked_list(sys_turn: dict) -> list[str]:
    r = (sys_turn.get("retriever_status") or {}).get("retrieved_api")
    if isinstance(r, dict) and r:
        return [k for k, _ in sorted(r.items(), key=lambda kv: -float(kv[1]))]
    if isinstance(r, list) and r:
        return [str(x) for x in r]
    return []


def fill_retriever_lists(items: list[dict], apis: list[dict], top_n: int) -> str:
    names = [a["full_name"] for a in apis]; docs = [api_text(a) for a in apis]
    located = [(it, locate(it)) for it in items]
    located = [(it, loc) for it, loc in located if loc is not None]
    if not located:
        return "none (no two-step dialogues)"
    q_tgt = [loc[0] for _, loc in located]; q_src = [loc[1] for _, loc in located]
    S_t, how = rank_matrix(q_tgt, docs); S_s, _ = rank_matrix(q_src, docs)
    for (it, loc), st, ss in zip(located, S_t, S_s):
        for turn, s in ((loc[2], st), (loc[3], ss)):
            order = np.argsort(-s)[:top_n]
            turn.setdefault("retriever_status", {})["retrieved_api"] = {names[i]: round(float(s[i]), 6) for i in order}
    return how + f" ({len(located)} two-step dialogues)"


# --------------------------------------------------------------------------
# 4. evaluate: the measured pipeline + chain-level bootstrap
# --------------------------------------------------------------------------

def load_supplies(graph_dir: Path) -> dict:
    sup = {}
    for r in json.loads((graph_dir / "all_edge_list_graph.json").read_text()):
        sup[(r["source"], r["target"])] = {norm(e["input_field"]) for e in r["edges"]}
    return sup


def evaluate(items: list[dict], apis: list[dict], graph: Graph, supplies: dict, K: int, n_boot: int, seed: int) -> dict:
    names = [a["full_name"] for a in apis]
    def candidates(target, missing):
        preds = graph.preds.get(target, []) if target in graph.idx else []
        if missing:
            narrowed = [s for s in preds if supplies.get((s, target), set()) & missing]
            if narrowed:
                return narrowed
        return preds

    per_case = []
    for it in items:
        loc = locate(it)
        if loc is None or not it.get("source") or not it.get("target"):
            continue
        _, _, tgt_turn, src_turn, missing = loc
        tgt_list, src_list = ranked_list(tgt_turn), ranked_list(src_turn)
        src, tgt = it["source"], it["target"]
        # unconstrained
        u_src = src_list[0] if src_list else None; u_tgt = tgt_list[0] if tgt_list else None
        # constrained by the graph, gold target
        cand = set(candidates(tgt, missing))
        c_list = [s for s in src_list if s in cand]
        # joint decoding over top-K targets
        rank_src = {a: r for r, a in enumerate(src_list)}; n_src = max(len(src_list), 1)
        best, best_score = (u_src, u_tgt), -1e9
        for rt, t in enumerate(tgt_list[:K]):
            for s_ in candidates(t, missing):
                if s_ in rank_src:
                    sc = (1 - rt / K) + (1 - rank_src[s_] / n_src)
                    if sc > best_score:
                        best, best_score = (s_, t), sc
        per_case.append({
            "pair": (src, tgt), "chain_len": len(it.get("chain", [])), "followup": it.get("followup_present", True),
            "u_src@1": u_src == src, "u_tgt@1": u_tgt == tgt, "u_pair@1": (u_src, u_tgt) == (src, tgt),
            "gold_in_candidates": src in cand, "n_candidates": len(cand),
            "c_src@1": bool(c_list) and c_list[0] == src, "c_src@5": src in c_list[:5],
            "tgt@K": tgt in tgt_list[:K], "joint_pair@1": best == (src, tgt),
        })

    metrics = ["u_src@1", "u_tgt@1", "u_pair@1", "gold_in_candidates", "c_src@1", "c_src@5", "tgt@K", "joint_pair@1"]
    by_pair = defaultdict(list)
    for c in per_case:
        by_pair[c["pair"]].append(c)
    pairs = list(by_pair)
    rnd = np.random.default_rng(seed)

    def pooled(cases):
        return {m: float(np.mean([c[m] for c in cases])) for m in metrics}
    def pair_weighted(groups):
        return {m: float(np.mean([np.mean([c[m] for c in g]) for g in groups])) for m in metrics}

    boots = {m: [] for m in metrics}
    for _ in range(n_boot):
        pick = rnd.integers(0, len(pairs), len(pairs))
        groups = [by_pair[pairs[i]] for i in pick]
        pw = pooled([c for g in groups for c in g])
        for m in metrics:
            boots[m].append(pw[m])
    ci = {m: [float(np.percentile(boots[m], 2.5)), float(np.percentile(boots[m], 97.5))] for m in metrics}

    return {
        "cases": len(per_case), "distinct_pairs": len(pairs), "K": K,
        "mean_candidates": float(np.mean([c["n_candidates"] for c in per_case])) if per_case else None,
        "pooled_over_cases": pooled(per_case),
        "chain_bootstrap_95ci": ci,
        "each_pair_counted_once": pair_weighted(list(by_pair.values())),
        "by_chain_length": {str(L): pooled([c for c in per_case if c["chain_len"] == L])
                            for L in sorted({c["chain_len"] for c in per_case})},
        "cases_with_followup_only": pooled([c for c in per_case if c["followup"]]) if any(c["followup"] for c in per_case) else None,
        "per_pair_accuracy": sorted([[list(p), len(g), round(float(np.mean([c["joint_pair@1"] for c in g])), 3)]
                                     for p, g in by_pair.items()], key=lambda r: -r[1]),
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    c1 = sub.add_parser("convert-apibank", help="API-Bank repo (DAMO-ConvAI/api-bank) -> ToolDial format")
    c1.add_argument("--src", type=Path, required=True); c1.add_argument("--out", type=Path, default=Path("data/ext/apibank"))
    c3 = sub.add_parser("convert-toolsandbox", help="ToolSandbox repo (apple/ToolSandbox) -> ToolDial format")
    c3.add_argument("--src", type=Path, required=True); c3.add_argument("--out", type=Path, default=Path("data/ext/toolsandbox"))
    c2 = sub.add_parser("convert-unified", help="unified JSONL + API json -> ToolDial format")
    c2.add_argument("--src", type=Path, required=True); c2.add_argument("--apis", type=Path, required=True)
    c2.add_argument("--out", type=Path, required=True); c2.add_argument("--name", default=None)
    for c in (c1, c2, c3):
        c.add_argument("--train-frac", type=float, default=0.0, help="0 = everything is test (zero-shot transfer)")
        c.add_argument("--val-frac", type=float, default=0.0); c.add_argument("--seed", type=int, default=0)

    r = sub.add_parser("retrieve", help="fill retriever lists in the converted dialogues")
    r.add_argument("--api-metadata", type=Path, required=True); r.add_argument("--data-dir", type=Path, required=True)
    r.add_argument("--top-n", type=int, default=50)

    b = sub.add_parser("bag", help="bootstrap-aggregated fine-tuning: B encoders on resampled chains")
    b.add_argument("--api-metadata", type=Path, required=True); b.add_argument("--data-dir", type=Path, required=True)
    b.add_argument("--graph-dir", type=Path, required=True); b.add_argument("--out-dir", type=Path, default=Path("output/bag"))
    b.add_argument("--bags", type=int, default=5); b.add_argument("--seed", type=int, default=0)
    b.add_argument("finetune_args", nargs=argparse.REMAINDER, help="extra flags passed to tooldial_finetune.py after --")

    e = sub.add_parser("evaluate", help="graph filter + joint decoding with chain-level intervals")
    e.add_argument("--api-metadata", type=Path, required=True); e.add_argument("--data-dir", type=Path, required=True)
    e.add_argument("--graph-dir", type=Path, required=True); e.add_argument("--split", default="test")
    e.add_argument("--K", type=int, default=5); e.add_argument("--bootstrap", type=int, default=1000)
    e.add_argument("--seed", type=int, default=0); e.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    if args.cmd == "convert-apibank":
        apis = apibank_apis(args.src); dialogues = apibank_dialogues(args.src)
        print(f"API-Bank: {len(apis)} API definitions, {len(dialogues)} dialogues")
        write_dataset(apis, dialogues, args.out, "apibank", args.train_frac, args.val_frac, args.seed)
    elif args.cmd == "convert-toolsandbox":
        apis = toolsandbox_tools(args.src); dialogues = toolsandbox_scenarios(args.src)
        print(f"ToolSandbox: {len(apis)} tools, {len(dialogues)} scenarios, "
              f"{sum(bool(d['dependencies']) for d in dialogues)} with an explicit dependency")
        write_dataset(apis, dialogues, args.out, "toolsandbox", args.train_frac, args.val_frac, args.seed)
    elif args.cmd == "bag":
        extra = [a for a in args.finetune_args if a != "--"]
        bag(args.api_metadata, args.data_dir, args.graph_dir, args.out_dir, args.bags, args.seed, extra)
    elif args.cmd == "convert-unified":
        apis = json.loads(args.apis.read_text())
        dialogues = [json.loads(l) for l in open(args.src, encoding="utf-8") if l.strip()]
        write_dataset(apis, dialogues, args.out, args.name or args.out.name, args.train_frac, args.val_frac, args.seed)
    elif args.cmd == "retrieve":
        apis = json.loads(args.api_metadata.read_text())
        for split in ("train", "val", "test"):
            f = args.data_dir / f"{split}.json"
            if not f.exists():
                continue
            items = json.loads(f.read_text())
            how = fill_retriever_lists(items, apis, args.top_n)
            f.write_text(json.dumps(items, indent=1))
            print(f"{split}: {len(items)} dialogues, retriever lists filled with {how}")
    elif args.cmd == "evaluate":
        apis = json.loads(args.api_metadata.read_text()); graph = Graph(args.graph_dir)
        apis = [a for a in apis if a["full_name"] in graph.idx]
        items = json.loads((args.data_dir / f"{args.split}.json").read_text())
        res = evaluate(items, apis, graph, load_supplies(args.graph_dir), args.K, args.bootstrap, args.seed)
        res["dataset"] = items[0].get("dataset") if items else None
        args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(res, indent=1))
        show = {k: res[k] for k in ("cases", "distinct_pairs", "mean_candidates", "pooled_over_cases", "chain_bootstrap_95ci", "each_pair_counted_once")}
        print(json.dumps(show, indent=1)); print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
