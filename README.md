# Unsupervised Analysis of National Energy Mixes (2000–2024)

This project groups 71 countries by the composition of their primary energy mix, compares OECD and non-OECD countries, and tests whether regression models forecast these mixes better than simple persistence. It was written for the course Advanced Data Analytics (HEC Lausanne, autumn 2026); the paper is in `paper.pdf`.

## Installation

Python 3.13.

```bash
git clone https://github.com/hadri1-bisch/Advanced-Data-Analysis.git
cd Advanced-Data-Analysis
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run

Run the notebooks in this order, each from top to bottom on a fresh kernel. Each one reads the files written by the previous ones.

| Notebook | What it does | Main output | Time |
|---|---|---|---|
| `notebooks/01_data_preparation.ipynb` | Cleans the raw data and selects the sample | `data/processed/df_analyse_c.pkl` | < 1 min |
| `notebooks/02_eda.ipynb` | Compares OECD and non-OECD countries, correlations | `df_analyse_c_enriched.csv`, figures | < 1 min |
| `notebooks/03_pca.ipynb` | Principal component analysis of four representations | `models/`, figures | < 1 min |
| `notebooks/04_clustering.ipynb` | Compares K-means, GMM and Ward; stability; retained typology | cluster assignments, figures | about 5 min |
| `notebooks/05_forecasting.ipynb` | Compares persistence, GPR and Ridge; projections for 2025–2030 | `forecast_2025_2030.pkl`, figures, LaTeX tables | about 20 min |

Times were measured on a 4-core CPU. No GPU is needed. Notebook 4 needs an internet connection to export the map.

From the repository root, the whole pipeline can also be run with:

```bash
for n in notebooks/0*.ipynb; do jupyter nbconvert --to notebook --execute --inplace "$n"; done
```

Figures and LaTeX tables are written to `notebooks/fig/`. Random seeds are fixed.

## Structure

```text
Advanced-Data-Analysis/
├── README.md
├── paper.pdf                              final paper
├── video_presentation.mov                 recorded presentation (about 15 min)
├── requirements.txt                       Python dependencies
├── .gitignore
├── data/
│   ├── owid_energy.csv                    raw data (Our World in Data)
│   └── processed/                         written by the notebooks
│       ├── df_analyse_c.pkl               N1: balanced panel, 71 countries, 2000–2024
│       ├── df_analyse_c_enriched.csv      N2: panel with OECD membership
│       ├── df_OCDE.pkl                    N2: OECD countries
│       ├── df_non_oecd.pkl                N2: non-OECD countries
│       ├── ward_cluster_assignment.pkl    N4: group of each country
│       ├── df_temporal_ward.pkl           N4: annual data with groups
│       ├── annual_cluster_profiles_ward.pkl   N4: annual average mix by group
│       ├── period_profiles_ward.pkl       N4: average mix by group and subperiod
│       ├── period_changes_ward.pkl        N4: change between subperiods by group
│       └── forecast_2025_2030.pkl         N5: projections and intervals
├── models/                                N3: fitted scalers, PCA models and scores (12 files)
├── notebooks/
│   ├── 01_data_preparation.ipynb          N1
│   ├── 02_eda.ipynb                       N2
│   ├── 03_pca.ipynb                       N3
│   ├── 04_clustering.ipynb                N4
│   ├── 05_forecasting.ipynb               N5
│   ├── diagnostic_gpr_h1.tex              N5: GPR diagnostics
│   └── fig/                               figures and LaTeX tables
└── src/
    ├── clustering_utils.py                log-ratio transform, clustering, stability, permutation test
    └── forecasting_utils.py               predictors, models, persistence, intervals, plots
```

## Data

`data/owid_energy.csv` is the Energy dataset of [Our World in Data](https://ourworldindata.org/datasets/energy/owid-energy), version of 10 September 2026 (19,494 rows, 130 columns). Our World in Data publishes its data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), unless stated otherwise. The original sources, including the Energy Institute and Ember, keep their own terms.

Suggested citation: Energy Institute, *Statistical Review of World Energy* (2026) and other sources, with major processing by Our World in Data.

Cleaning, in notebook 1:

- The period is limited to 2000–2024: 6,324 rows and 255 entities, including aggregates such as continents.
- Entities without all 25 years are removed: 6,250 rows and 250 entities remain.
- 501 blank biofuel shares are set to zero, because the eight other shares already sum to 100%.
- Aggregates and countries with a missing energy or electricity value are removed. The final sample has 71 countries (36 OECD, 35 non-OECD) and 1,775 rows.
- GDP is missing in 142 rows (2023–2024). It is not imputed and not used in any model.

The year 2025 is used only once, to check the projections.

## Tools

The use of generative AI is declared in the appendix of the paper and in the code where it applies.
