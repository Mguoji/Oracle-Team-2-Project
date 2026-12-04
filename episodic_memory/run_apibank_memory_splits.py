#!/usr/bin/env python3
"""Run all requested methods on identical conversation splits; report EVERY seed.
Results are split-sensitivity summaries, not independent dataset replications.
Dense embeddings are cached across seeds; lexical vocabulary is refitted per split.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
from tooldial_apibank_memory import run, METRICS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,required=True)
    p.add_argument('--methods',nargs='+',choices=['popularity','tfidf','sentence_transformer'],default=['popularity','tfidf','sentence_transformer'])
    p.add_argument('--encoder',default='sentence-transformers/all-MiniLM-L6-v2')
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(10)))
    p.add_argument('--neighbors',type=int,default=3)
    p.add_argument('--weights',type=float,nargs='+',default=[0,.1,.25,.5,1])
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--out-dir',type=Path,default=Path('comparison_results'))
    a=p.parse_args()
    import math
    if len(set(a.seeds))!=len(a.seeds): p.error('Seeds must be distinct')
    if a.neighbors<1 or a.bootstrap<1 or any(not math.isfinite(w) or w<0 for w in a.weights): p.error('Invalid numerical arguments')
    # Refuse reuse to prevent a failed run leaving an old summary looking current.
    if a.out_dir.exists() and any(a.out_dir.iterdir()): p.error('Output directory is not empty; choose a new --out-dir')
    a.out_dir.mkdir(parents=True,exist_ok=True)
    methods=list(dict.fromkeys(a.methods)); rows=[]
    for seed in a.seeds:
        print(f'Running seed {seed}',flush=True)
        r=run(a.project_dir.resolve(),seed,methods,a.encoder,a.neighbors,a.weights,a.bootstrap,a.out_dir/'encoder_cache')
        (a.out_dir/f'seed_{seed}.json').write_text(json.dumps(r,indent=2))
        for method,res in r['results'].items():
            row=dict(seed=seed,method=method,test_cases=r['split_counts']['test']['episodes'],selected_weight=res['selected_weight'])
            for metric in METRICS:
                for condition in ('no_memory','with_memory','improvement'):
                    row[f'{condition}_{metric}']=res[condition][metric]
            rows.append(row)
    summary=dict(primary_metric='joint_pair_accuracy',validation_selection_metric='joint_pair_accuracy',seeds=a.seeds,
        note='Unweighted means across overlapping conversation splits; SD/ranges are descriptive, not confidence intervals.',methods={})
    for method in methods:
        rr=[r for r in rows if r['method']==method]; entry={}
        for metric in METRICS:
            entry[metric]={}
            for condition in ('no_memory','with_memory','improvement'):
                values=[r[f'{condition}_{metric}'] for r in rr]
                entry[metric][condition]=dict(mean=statistics.mean(values),split_sd=statistics.stdev(values) if len(values)>1 else None,minimum=min(values),maximum=max(values))
            deltas=[r[f'improvement_{metric}'] for r in rr]
            entry[metric]['splits_improved']=sum(d>1e-12 for d in deltas)
            entry[metric]['splits_tied']=sum(abs(d)<=1e-12 for d in deltas)
            entry[metric]['splits_worsened']=sum(d < -1e-12 for d in deltas)
        summary['methods'][method]=entry
    with (a.out_dir/'per_split.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (a.out_dir/'summary.json').write_text(json.dumps(summary,indent=2))
    # Six rows, one per method/condition, ready for the executive comparison.
    with (a.out_dir/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['method','condition',*METRICS]);writer.writeheader()
        for method,entry in summary['methods'].items():
            for condition in ('no_memory','with_memory'):
                row=dict(method=method,condition=condition,**{m:entry[m][condition]['mean'] for m in METRICS})
                writer.writerow(row)
                print(method,condition, f"joint pair accuracy: {row['joint_pair_accuracy']:.1%}")
    print('Saved results in',a.out_dir.resolve())


if __name__=='__main__': main()
