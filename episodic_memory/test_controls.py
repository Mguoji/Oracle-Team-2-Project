"""Control checks using the packaged API-Bank data; no encoder download needed.
Run: python test_controls.py --project-dir ./project
"""
import argparse
from copy import deepcopy
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import memory_core as core
from tooldial_apibank_memory import run


def main():
    p=argparse.ArgumentParser();p.add_argument('--project-dir',type=Path,required=True);a=p.parse_args()
    episodes=core.load_episodes(a.project_dir)
    split=core.split_episodes(episodes,42)
    with tempfile.TemporaryDirectory() as cache:
        params=(a.project_dir,42,['popularity','tfidf'],'unused',3,[0,.1,.25,.5,1],20,Path(cache))
        original=run(*params)
        # Holdout-label audit: altering TEST targets must not affect selected lambda,
        # predictions or neighbors. It should affect only scoring/diagnostics.
        test_groups={e['group'] for e in split['test']}
        changed=deepcopy(episodes)
        for e in changed:
            if e['group'] in test_groups: e['target']='DeleteAlarm'
        with patch.object(core,'load_episodes',return_value=changed):
            altered=run(*params)
        for method in original['results']:
            before=original['results'][method];after=altered['results'][method]
            assert before['selected_weight']==after['selected_weight']
            assert before['validation_joint_pair_accuracy']==after['validation_joint_pair_accuracy']
            for x,y in zip(before['cases'],after['cases']):
                assert x['neighbors']==y['neighbors']
                for condition in ('no_memory','with_memory'):
                    assert x[condition]['target']==y[condition]['target']
                    assert x[condition]['source']==y[condition]['source']
        # Zero similarity must yield no arbitrary memory votes.
        votes,_=core.memory_scores(np.zeros((1,2)),np.zeros((2,2)),
            [{'target':'A','origin_id':'1'},{'target':'B','origin_id':'2'}],['A','B'],3)
        assert np.all(votes==0)
        # Unchanged TF-IDF baseline should reproduce the original seed-42 result.
        assert original['results']['tfidf']['no_memory']['joint_pair_accuracy']==3/22
        # Every record is scored on the same case order in the two base methods.
        assert [c['episode'] for c in original['results']['popularity']['cases']]==[c['episode'] for c in original['results']['tfidf']['cases']]
    print('PASS: held-out labels cannot change selection/predictions; zero-overlap memory; baseline regression; matched cases.')


if __name__=='__main__': main()
