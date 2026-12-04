#!/usr/bin/env python3
"""One split of a controlled 3 x 2 API-Bank adaptation experiment.

Primary metric: joint_pair_accuracy (both source and target correct).
This matches the meaning, not the dataset/decoder, of historical joint accuracy.
All methods share TF-IDF memory retrieval AND TF-IDF graph-source ranking.
Only the base target scorer varies: popularity, TF-IDF, SentenceTransformer.
Memory is frozen; lambda is selected on validation joint pair accuracy, never test.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import memory_core as core

METRICS = {'joint_pair_accuracy': 'pair_hit', 'target_top1_accuracy': 'target_hit',
           'target_top5_accuracy': 'target_top5_hit'}


def measure(predictions):
    return {name: float(np.mean([p[key] for p in predictions])) for name, key in METRICS.items()}


def dense_vectors(texts, model_name, cache_dir):
    # A fixed encoder may encode all requests without using held-out labels.
    # Cache depends on model identifier and full text list, not labels or split seed.
    # If files at a local model path change, clear the cache or use a new cache folder.
    key = hashlib.sha256(json.dumps([model_name, texts]).encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / (key + '.npy')
    if path.exists():
        return np.load(path)
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError('SentenceTransformer requested: install sentence-transformers. No silent fallback is used.') from error
    model = SentenceTransformer(model_name)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    np.save(path, vectors)
    return vectors


def run(project, seed, methods, encoder, neighbors, weights, bootstrap_samples, cache_dir):
    apis = json.loads((project / 'data/ext/apibank/apis.json').read_text())
    names = [a['full_name'] for a in apis]
    episodes = core.load_episodes(project)
    if {e['target'] for e in episodes} - set(names):
        raise ValueError('Episode target absent from catalogue')
    splits = core.split_episodes(episodes, seed)
    memory, validation, test = [splits[s] for s in ('memory','validation','test')]
    # Explicit audit: no original conversation group crosses a split boundary.
    groups = {s: {e['group'] for e in es} for s, es in splits.items()}
    assert not (groups['memory'] & groups['test'] or groups['memory'] & groups['validation'] or groups['validation'] & groups['test'])
    docs = [core.api_text(a) for a in apis]
    texts = docs + [e['query'] for e in episodes]
    lexical = core.encode(texts, None, docs + [e['query'] for e in memory])
    dense = dense_vectors(texts, encoder, cache_dir) if 'sentence_transformer' in methods else None
    q_index = {id(e): i + len(docs) for i,e in enumerate(episodes)}
    vectors = {s: lexical[[q_index[id(e)] for e in es]] for s,es in splits.items()}
    direct = {s: vectors[s] @ lexical[:len(docs)].T for s in ('validation','test')}
    support, retrieved = {}, {}
    for s in ('validation','test'):
        support[s], retrieved[s] = core.memory_scores(vectors[s], vectors['memory'], memory, names, neighbors)
    counts = Counter(e['target'] for e in memory)
    prior = np.array([counts[n] / len(memory) for n in names])
    supplies = core.graph_candidates(project / 'output/ext/apibank/graph/all_edge_list_graph.json')

    def predictions(es, scores, source_scores):
        # Fixed source rule for every condition, even when base target encoder changes.
        return core.pairs(es, core.predict(scores, names), source_scores, names, supplies)

    results = {}
    for method in methods:
        base = {}
        for s in ('validation','test'):
            if method == 'popularity':
                # Frequency of dependency EPISODES, not unique conversations.
                # Ties in target ranking use the shared catalogue order.
                base[s] = np.tile(prior, (len(splits[s]), 1))
            elif method == 'tfidf':
                base[s] = direct[s]
            else:
                base[s] = dense[[q_index[id(e)] for e in splits[s]]] @ dense[:len(docs)].T
        scores = {}
        for w in sorted(set([0.] + weights)):
            pred = predictions(validation, base['validation'] + w*support['validation'], direct['validation'])
            scores[w] = measure(pred)['joint_pair_accuracy']
        # Same search grid, same PRIMARY validation metric, independent weight per base.
        best = max(scores, key=lambda w: (scores[w], -w))
        before = predictions(test, base['test'], direct['test'])
        after = predictions(test, base['test'] + best*support['test'], direct['test'])
        delta = {m: measure(after)[m]-measure(before)[m] for m in METRICS}
        raw_ci = core.bootstrap(test,before,after,seed,bootstrap_samples)
        by_pair = defaultdict(list)
        for i,e in enumerate(test): by_pair[(e['source'], e['target'])].append(i)
        pair_results = [dict(source=s,target=t,cases=len(ix),
            no_memory=measure([before[i] for i in ix]), with_memory=measure([after[i] for i in ix]))
            for (s,t),ix in sorted(by_pair.items())]
        results[method] = dict(selected_weight=best, validation_joint_pair_accuracy=scores,
            no_memory=measure(before),with_memory=measure(after),improvement=delta,
            paired_pair_cluster_95ci={m:raw_ci[k]['pair_cluster_95ci'] for m,k in METRICS.items()},
            per_pair=pair_results,
            cases=[dict(episode=e,no_memory=b,with_memory=a,neighbors=n,
                target_seen_in_memory=e['target'] in counts)
                for e,b,a,n in zip(test,before,after,retrieved['test'])])
    return dict(schema_version=2, seed=seed, primary_metric='joint_pair_accuracy',
        validation_selection_metric='joint_pair_accuracy', encoder=encoder if dense is not None else None,
        controls=dict(memory_retriever='TF-IDF; identical across methods',source_ranker='TF-IDF; identical across conditions',
            neighbors=neighbors,weights=weights,tie_break='smaller lambda; catalogue order for target ties'),
        split_counts={s:dict(episodes=len(es),conversations=len(groups[s]),pairs=len({(e['source'],e['target']) for e in es})) for s,es in splits.items()},
        split_groups={s:sorted(gs) for s,gs in groups.items()},
        memory_target_counts=dict(counts),test_source_counts=dict(Counter(e['source'] for e in test)),
        assumptions=['Within-API-Bank adaptation; pairs/APIs may overlap splits.',
            'Original and exact duplicate conversations grouped; paraphrases not deduplicated.',
            'Heuristic dependencies and user-context alignment require manual audit.',
            'Gold missing-parameter names supplied; no future tool outputs/messages in queries.',
            'Not directly comparable to historical zero-shot full-test joint decoding.',
            'Source choice fixed to TF-IDF; all variants select target first.'],results=results)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,required=True)
    p.add_argument('--methods',nargs='+',choices=['popularity','tfidf','sentence_transformer'],default=['popularity','tfidf','sentence_transformer'])
    p.add_argument('--encoder',default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--neighbors',type=int,default=3)
    p.add_argument('--weights',type=float,nargs='+',default=[0,.1,.25,.5,1])
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--cache-dir',type=Path,default=Path('.encoder_cache'))
    p.add_argument('--out',type=Path,default=Path('comparison_seed42.json'))
    a=p.parse_args()
    if a.neighbors<1 or a.bootstrap<1 or any(not np.isfinite(w) or w<0 for w in a.weights): p.error('Invalid neighbors, bootstrap or weights')
    report=run(a.project_dir.resolve(),a.seed,list(dict.fromkeys(a.methods)),a.encoder,a.neighbors,a.weights,a.bootstrap,a.cache_dir)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2))
    for name,r in report['results'].items():
        print(name,'lambda=',r['selected_weight'],'joint pair:',r['no_memory']['joint_pair_accuracy'],'->',r['with_memory']['joint_pair_accuracy'])
    print('Saved',a.out.resolve())


if __name__=='__main__': main()
