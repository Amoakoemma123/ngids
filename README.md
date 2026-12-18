# ngids: identity, neighbourhood and behaviour in graph-based IoT intrusion detection

Code and result files for experiments on whether graph-based IoT intrusion detectors recognise attacks or attackers.
Seven detectors (an identity-only probe; random forests on flow features, flow + identity, and flow + the neighbourhood
aggregates a one-hop GNN can see; GCN, GraphSAGE and GATv2 edge classifiers) are evaluated on TON_IoT and IoT-23 under
chronological and host- or capture-disjoint splits, with five seeds and Holm-corrected paired tests.

## Layout

```
configs/    datasets.yaml (paths), attack_mapping.yaml (label -> harmonised family), protocols.yaml (splits)
ngids/      data/ (loaders to a shared Zeek schema), splits.py (TF, H, TFC, CD and others), graph.py, features.py
            (train-only preprocessing), models/ (baselines, GNN edge classifiers), p1.py, p1_swap.py (identity-swap
            counterfactuals), p2*.py, metrics.py,
            stats.py (paired tests, Holm), runlog.py (run records with commit and config hash)
scripts/    one script per stage: 00_audit*.py (data audits), 01_iot23_convert.py, p1_iot23_prep.py,
            p1_run.py, p1_summary.py, p1_swap_summary.py, p2_*.py
tests/      protocol rules on synthetic data: python -m pytest -q tests
results/    S0_audit/<dataset>/ (audits), P1/<dataset>/ (per-seed run records + summary_<protocol>.{json,md}),
            P1_swap/<dataset>/ (identity-swap runs), P2/ (temporal-memory experiments; P2/iot23: capture-disjoint
            carried-vs-reset memory arm), */logs/ (run logs)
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
python scripts/p1_run.py --dataset ton_iot_full --protocol H --seeds 0 1 2 3 4 --swap --stage P1_swap
python scripts/p2_iot23_carry.py --seeds 0 1 2 3 4                                 # IoT-23 memory arm (GPU for TGN)
python scripts/p2_paper_values.py     # every P2 number/table from results/P2 -> papers/P2/{values.json,macros.tex,tables}
python scripts/p2_paper_figure.py     # P2 figure (per-seed memory effects) -> papers/P2/figures
```

Each run writes a JSON record (configuration, commit, metrics per detector and seed) to `results/P1/<dataset>/`;
existing records are never overwritten. `results/P2/iot23/carry_tgn_rebuilt_f41b7cc.json` is the
summary of the TGN run rebuilt from its per-episode files (`scripts/p2_iot23_carry_rebuild.py`), because the run's own
summary could not be saved under a name already in use.
`scripts/p2_paper_values.py` computes one value (the share of test benign flows that involve swap partners) from the
rebuilt TON_IoT stream in `data/interim`; without it, that value is skipped with a note.

Environment: Python 3.10, PyTorch 2.1.2, PyTorch Geometric, scikit-learn, pandas (see `requirements.txt`).
Local paths in the logs are replaced by `<repo>` and `<home>`.

## Licence

Code: MIT (`LICENSE`). Result files in `results/`: CC BY 4.0 (`LICENSE-RESULTS.md`).
