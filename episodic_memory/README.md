# Episodic memory workstream

Controlled popularity / TF-IDF / SentenceTransformer target prediction, with memory
on and off. Existing internal layout is preserved, including project/ snapshots.

## Setup from the repository root

```bash
python3 scripts/restore_assets.py --archive /path/to/final_code_submission-20261203T231521Z-1-001.zip --group memory_data
# Optional: restore main fine-tuned encoder for its comparison.
python3 scripts/restore_assets.py --archive /path/to/final_code_submission-20261203T231521Z-1-001.zip --group memory_model
cd workstreams/episodic_memory
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-cache-dir -r requirements.txt
python test_controls.py --project-dir ./project
```

## Pretrained comparison (six conditions)

```bash
python run_apibank_memory_splits.py --project-dir ./project --out-dir runs/pretrained
```

## Fine-tuned comparison (two additional conditions)

```bash
python run_apibank_memory_splits.py --project-dir ./project --methods sentence_transformer --encoder ./project/output/encoder_finetuned --out-dir runs/finetuned
```

Use a fresh output directory for every run. Fine-tuning targeted source selection;
this experiment measures transfer of those weights to target selection. Both use the
same TF-IDF memory retrieval and graph-source ranker. Never merge encoder results under
the generic sentence_transformer key without also recording encoder identity.

## Files

- tooldial_apibank_memory.py: one controlled split and validation weight selection.
- memory_core.py: parsing, grouped splits, TF-IDF, memory votes and graph scoring.
- run_apibank_memory_splits.py: repeated matched splits and summary tables.
- test_controls.py: held-out-label and matched-baseline checks.
- results/: curated prior records; runs/: ignored new full run outputs.
- project/code/: snapshot dependencies copied from the retrieval workstream.

RUN_GUIDE.txt is retained from the standalone package; its paths assume this working
directory. It previously bundled raw assets; in THIS repository restore them first.
