#!/usr/bin/env python3
"""Shared parsing, conversation splits, TF-IDF, frozen memory and graph utilities.
Adapted from the original experiment; command-line evaluation lives in
tooldial_apibank_memory.py. TF-IDF vocabulary is fitted on catalogue + memory only.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys
from collections import Counter, defaultdict
import re
import numpy as np


def load_episodes(project):
    sys.path.insert(0, str(project / 'code'))
    spec = importlib.util.spec_from_file_location('apibank_converter', project / 'code/tooldial_extend.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw = module.apibank_dialogues(project / 'data/ext/src/DAMO-ConvAI/api-bank')
    if not raw:
        raise ValueError('No original API-Bank logs found under data/ext/src/DAMO-ConvAI/api-bank')
    episodes = []
    for dialogue in raw:
        turns = dialogue['turns']
        # Fingerprint raw content to prevent duplicate files crossing splits.
        group = hashlib.sha256(json.dumps(turns, sort_keys=True).encode()).hexdigest()
        for i, j, missing in module.dependencies(turns):
            messages = [t['text'] for t in turns[:i] if t['role'] == 'user' and t.get('text', '').strip()]
            if not messages:
                continue
            episodes.append(dict(origin_id=dialogue['id'], group=group,
                source=turns[i]['name'], target=turns[j]['name'], missing=sorted(missing),
                query='\n'.join(messages), source_turn=i, target_turn=j))
    return episodes


def split_episodes(episodes, seed):
    groups = sorted({e['group'] for e in episodes})
    if len(groups) < 5:
        raise ValueError('At least five distinct original conversations are required.')
    random.Random(seed).shuffle(groups)
    a, b = max(1, int(.6 * len(groups))), max(2, int(.8 * len(groups)))
    assignment = {g: ('memory' if k < a else 'validation' if k < b else 'test') for k, g in enumerate(groups)}
    return {s: [e for e in episodes if assignment[e['group']] == s] for s in ('memory', 'validation', 'test')}


def api_text(a):
    return ' '.join([a['full_name'], a.get('description') or ''] +
        [str(p.get('name', '')) + ' ' + str(p.get('description') or '')
         for p in a.get('required_parameters', []) + a.get('optional_parameters', [])])


def encode(texts, encoder, fit_texts):
    if encoder:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(encoder).encode(texts, normalize_embeddings=True, show_progress_bar=True)
    # Smoothed TF-IDF with word unigrams/bigrams, sublinear TF and L2 norm.
    def terms(text):
        words = re.findall(r"(?u)\b\w\w+\b", text.lower())
        return words + [a + ' ' + b for a, b in zip(words, words[1:])]
    df = Counter()
    for text in fit_texts:
        df.update(set(terms(text)))
    vocabulary = {word: i for i, word in enumerate(sorted(df))}
    idf = np.array([np.log((1 + len(fit_texts)) / (1 + df[word])) + 1 for word in vocabulary])
    matrix = np.zeros((len(texts), len(vocabulary)))
    for row, text in enumerate(texts):
        for word, count in Counter(terms(text)).items():
            if word in vocabulary:
                matrix[row, vocabulary[word]] = (1 + np.log(count)) * idf[vocabulary[word]]
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def memory_scores(query_vectors, memory_vectors, memory, names, k):
    similarities = query_vectors @ memory_vectors.T
    votes = np.zeros((len(query_vectors), len(names)))
    indices = {n: i for i, n in enumerate(names)}
    neighbors = []
    for row, sim in enumerate(similarities):
        top = np.argsort(-sim, kind='stable')[:k]
        weights = np.maximum(sim[top], 0)
        total = weights.sum()
        for idx, weight in zip(top, weights):
            if total:
                votes[row, indices[memory[idx]['target']]] += weight / total
        neighbors.append([dict(origin_id=memory[idx]['origin_id'], target=memory[idx]['target'],
                               similarity=float(sim[idx])) for idx in top])
    return votes, neighbors


def graph_candidates(graph_file):
    supplies = defaultdict(lambda: defaultdict(set))
    for row in json.loads(graph_file.read_text()):
        for edge in row['edges']:
            supplies[row['target']][row['source']].add(norm(edge['input_field']))
    return supplies


def norm(value):
    return ''.join(c for c in str(value).lower() if c.isalnum())


def predict(scores, names):
    results = []
    for row in scores:
        order = np.argsort(-row, kind='stable')
        target = names[order[0]]
        # Source score is fixed across conditions: same query/API similarity.
        results.append(dict(target=target, top5=[names[i] for i in order[:5]]))
    return results


def pairs(episodes, predictions, source_scores, names, supplies):
    idx = {n: i for i, n in enumerate(names)}
    for e, p, row in zip(episodes, predictions, source_scores):
        candidates = supplies.get(p['target'], {})
        narrowed = [s for s, fields in candidates.items() if fields & set(e['missing'])]
        choices = narrowed or list(candidates)
        choices = [s for s in choices if s in idx]
        p['source'] = max(sorted(choices), key=lambda s: row[idx[s]]) if choices else None
        p['target_hit'] = p['target'] == e['target']
        p['target_top5_hit'] = e['target'] in p['top5']
        p['pair_hit'] = p['target_hit'] and p['source'] == e['source']
    return predictions


def metrics(rows):
    return {key: float(np.mean([r[key] for r in rows])) for key in ('target_hit', 'target_top5_hit', 'pair_hit')}


def bootstrap(episodes, before, after, seed, samples):
    groups = defaultdict(list)
    for i, e in enumerate(episodes):
        groups[(e['source'], e['target'])].append(i)
    blocks = list(groups.values())
    rng = np.random.default_rng(seed)
    result = {}
    for metric in ('target_hit', 'target_top5_hit', 'pair_hit'):
        delta = np.array([int(b[metric]) - int(a[metric]) for a, b in zip(before, after)])
        draws = [float(delta[np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])].mean())
                 for _ in range(samples)]
        result[metric] = dict(delta=float(delta.mean()), pair_cluster_95ci=np.percentile(draws, [2.5, 97.5]).tolist())
    return result

