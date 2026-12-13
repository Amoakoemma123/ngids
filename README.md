# ngids: identity, neighbourhood and behaviour in graph-based IoT intrusion detection

Code and result files for experiments on whether graph-based IoT intrusion detectors recognise attacks or attackers.
Seven detectors (an identity-only probe; random forests on flow features, flow + identity, and flow + the neighbourhood
aggregates a one-hop GNN can see; GCN, GraphSAGE and GATv2 edge classifiers) are evaluated on TON_IoT and IoT-23 under
chronological and host- or capture-disjoint splits, with five seeds and Holm-corrected paired tests.

## Layout

```
configs/    datasets.yaml (paths), attack_mapping.yaml (label -> harmonised family), protocols.yaml (splits)
ngids/      data/ (loaders to a shared Zeek schema), splits.py (TF, H, TFC, CD and others), graph.py, features.py
            (train-only preprocessing), models/ (baselines, GNN edge classifiers), p1.py, p2*.py, metrics.py,
            stats.py (paired tests, Holm), runlog.py (run records with commit and config hash)
scripts/    one script per stage: 00_audit*.py (data audits), 01_iot23_convert.py, p1_iot23_prep.py,
            p1_run.py, p1_summary.py, p2_*.py
tests/      protocol rules on synthetic data: python -m pytest -q tests
results/    S0_audit/<dataset>/ (audits), P1/<dataset>/ (per-seed run records + summary_<protocol>.{json,md}),
            P2/ (temporal-memory experiments), */logs/ (run logs)
```

## Data

Not included. Download and place under `data/raw/` (see `configs/datasets.yaml`):

* TON_IoT network data (full Zeek CSVs with timestamps): https://research.unsw.edu.au/projects/toniot-datasets
* IoT-23 (Garcia, Parmisano and Erquiaga, 2020): https://doi.org/10.5281/zenodo.4743746

## Reproducing the main runs

```
python scripts/00_audit.py ton_iot_full
python scripts/01_iot23_convert.py && python scripts/p1_iot23_prep.py
python scripts/p1_run.py --dataset ton_iot_full --protocol TF --seeds 0 1 2 3 4     # also: --protocol H
python scripts/p1_run.py --dataset iot23_p1 --protocol TFC --seeds 0 1 2 3 4        # also: --protocol CD
python scripts/p1_summary.py --dataset iot23_p1 --protocol CD --ref rf_flow
```

Each run writes a JSON record (configuration, commit, metrics per detector and seed) to `results/P1/<dataset>/`;
existing records are never overwritten.

Environment: Python 3.10, PyTorch 2.1.2, PyTorch Geometric, scikit-learn, pandas (see `requirements.txt`).
Local paths in the logs are replaced by `<repo>` and `<home>`.
