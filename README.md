# TIDE-Net: leakage-free early warning of microcystin exceedance in Lake Erie

Code, configuration and out-of-fold predictions for the manuscript

> Sukkuea, A.; Tharu, N.K.; Akkajit, P. *TIDE-Net: Calibrated, Leakage-Free Early Warning of Microcystin Exceedance in Lake Erie with a Censoring- and Missingness-Aware Time-Decay Attention Network.* Submitted to *Machine Learning and Knowledge Extraction* (2026).

TIDE-Net is a time-interval-decay attention network for weekly harmful-algal-bloom monitoring data. It tokenises each variable, learns embeddings for missing and below-detection values, masks inputs during training (token dropout), attends over a station's past sampling events with learnable memory half-lives, and is trained with a left-censored (Tobit) likelihood. It returns a point estimate, its uncertainty and a coherent probability that particulate microcystin (pMC) exceeds 1 µg/L.

## Repository layout

```
notebooks/TIDE_Net_HAB.ipynb     full pipeline (Google Colab, one GPU): data download, cleaning, six protocols, all models,
                                 metrics, paired and station-season block bootstrap tests, ablation, interpretability, figures
scripts/extra_analysis.py        paired Brier table (manuscript Table 4), primary endpoints with block bootstrap (Table 5),
                                 half-lives and surrogate-tree fidelity, from the saved predictions
scripts/r2_paired.py             paired bootstrap of Chl-a R² differences (Section 4.3)
scripts/station_map.py           station map (Figure 2)
scripts/appendix_figs.py         data coverage (Figure 3), CRPS (Figure A1) and permutation importance (Figure A2)
results/run_config.json          configuration and package versions of the reported run
results/tide_info.jsonl          per-fold training log of TIDE-Net (epochs, validation NLL, learned decay rates, attention)
results/tables/                  all tables of the manuscript as CSV
results/figures/                 all result figures
results/data/clean.csv           harmonised 2012-2021 dataset (1781 samples) used by every model
results/preds/preds.zip          out-of-fold predictions of every model, task, protocol and seed (363 CSV files)
results/preds_tuned/preds_tuned.zip  out-of-fold predictions of the tuned baselines (ridge, RF, XGBoost, MLP; P2-P5; 128 CSV files)
results/tuned_configs.jsonl      hyperparameter configuration selected for every tuned baseline, fold and target
notebooks/TIDE_Net_revision_R1.ipynb  analyses added in revision: sampling irregularity, forecast skill by horizon (Table 8),
                                 ten-seed ablation with paired bootstrap CIs (Table 9), tuned baselines (Table 6, Table A1)
revision/scripts/                stand-alone versions of the revision analyses (tuned_baselines.py, tuned_tests.py,
                                 horizon.py, ablation_ci.py; tide_lib.py holds the shared model and data code)
revision/tables/                 result tables of the revision analyses as CSV
```

## Figure files and manuscript numbering

| Manuscript | File in `results/figures/` |
|---|---|
| Figure 2 (stations) | `fig_stations.png` |
| Figure 3 (data coverage) | `figA1_data.png` |
| Figure 5 (Brier score) | `fig5_brier_pmc.png` (redrawn in the manuscript) |
| Figure 6 (interpretability) | `fig3_interpret.png` |
| Figure 8 (R² by protocol) | `fig2_protocols.png` (redrawn in the manuscript) |
| Figure A1 (CRPS) | `figA3_crps.png` |
| Figure A2 (permutation importance) | `figA2_importance.png` |

`fig1_eda.png`, `fig4_importance.png` and `fig6_crps.png` are the notebook's raw versions of Figures 3, A2 and A1.

## Data

The monitoring data are the NOAA GLERL / CIGLR western Lake Erie harmful-algal-bloom monitoring records, openly available from the NOAA National Centers for Environmental Information, <https://doi.org/10.25921/11da-3x54> (accessions 0187718, 2012–2018; 0209116, 2019; 0254720, 2020–2021). The notebook downloads them automatically. `results/data/clean.csv` is the harmonised version after the cleaning described in Section 3.1 of the manuscript. Please cite the data as

> Boegehold, A.G.; Burtner, A.M.; Camilleri, A.C.; et al. Routine monitoring of western Lake Erie to track water quality changes associated with cyanobacterial harmful algal blooms. *Earth Syst. Sci. Data* **2023**, *15*, 3853–3868. https://doi.org/10.5194/essd-15-3853-2023

The shoreline in the station map is from Natural Earth (public domain).

## Software

Python 3 on the Google Colab GPU runtime (one NVIDIA T4) with PyTorch 2.11.0 and XGBoost 3.4.1; the full configuration is in `results/run_config.json`.

## Reproducing the results

1. Open `notebooks/TIDE_Net_HAB.ipynb` in Google Colab with a GPU runtime and run all cells (`QUICK_MODE = False`). The main grid took about 95 min on one NVIDIA T4; the run is cached and resumable on Google Drive.
2. To recompute the statistical tests and figures from the saved predictions without retraining:

```bash
pip install numpy pandas scipy scikit-learn matplotlib
cd results && unzip preds/preds.zip && unzip preds_tuned/preds_tuned.zip && cd ..   # CSVs go to results/preds/ and results/preds_tuned/
python scripts/extra_analysis.py results results/tables
python scripts/r2_paired.py results
python scripts/station_map.py results results/figures
python scripts/appendix_figs.py results results/figures
```

Reported run: PyTorch 2.11.0, XGBoost 3.4.1, Python 3 (see `results/run_config.json`).

### Prediction files

Each file in `preds.zip` is named `TASK__PROTOCOL__MODEL__sSEED.csv` and holds one row per test sample and target with the columns `task, protocol, model, seed, fold, row, site, year, target, y, ycens, yobs, mu, sigma, mu_lat, p_exc, clim` (targets on the log1p scale; `p_exc` is the probability that pMC exceeds 1 µg/L). TIDE-Net-E and MLP-E are the equal-weight Gaussian mixtures of the five seeds (Equation 9) and are rebuilt from the member files.

## Tasks and protocols

| Task | Description |
|---|---|
| NOW-LC | soft sensor: Chl-a and pMC from in-situ variables only |
| FC-1 | forecast of the next sampling event (≤ 21 days) from all variables and the six previous events |
| NOW-LAB, NOW-LC-LEAKYPREP | auxiliary tasks for the leakage experiments |

| Protocol | Test data |
|---|---|
| P0 | random 20% of samples (5 folds) |
| P1 | random 20% of sampling events |
| P2 | one later year (forward chaining) |
| P3 | one held-out station (n ≥ 60) |
| P4 | one held-out year |
| P5 | external period 2019–2021 |

## License

Code: MIT (see `LICENSE`). The NOAA monitoring data are U.S. government data, distributed under the terms set by NOAA NCEI.
