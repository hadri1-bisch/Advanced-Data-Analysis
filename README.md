# Advanced-Data-Analysis Unsupervised Analysis of International Energy Transition Pathways (2000–2025): Energy Mix Typologies and Positioning of OECD Countries

This repository contains the data preparation pipeline, exploratory data analysis, dimensionality reduction (PCA), clustering, and compositional forecasting framework developed for the Advanced Data Analysis university course. The project analyzes and forecasts national primary energy shares (*_energy_share_pct) from 2000 to 2025, producing multi-horizon projections for 2026–2030 while respecting compositional constraints (strict positivity and unit sum, i.e., $100\%$).

Repository Structure

Reference branch: final

Advanced-Data-Analysis/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── owid_energy.csv                           # Raw Our World in Data energy dataset
│   └── processed/
│       ├── df_analyse_c.pkl                      # Cleaned panel dataset (46 countries, 2000–2025)
│       ├── df_analyse_c_enriched.csv             # Enriched dataset exported as CSV
│       ├── df_OCDE.pkl                           # OECD country subset
│       ├── df_non_oecd.pkl                       # Non-OECD country subset
│       ├── ward_cluster_assignment.pkl           # Ward hierarchical cluster assignments
│       ├── df_temporal_ward.pkl                  # Temporal panel merged with Ward clusters
│       ├── annual_cluster_profiles_ward.pkl      # Annual energy mix profiles by Ward cluster
│       ├── period_profiles_ward.pkl              # Period-level profiles by Ward cluster
│       ├── period_changes_ward.pkl               # Period-to-period energy mix changes by cluster
│       └── forecast_2025_2030.pkl                # Generated forecasts for 2025–2030
├── models/
│   ├── df_diff_pca.pkl                           # PCA-transformed first-difference features
│   ├── df_dynamics_pca.pkl                       # PCA-transformed dynamics features
│   ├── df_mean_pca.pkl                           # PCA-transformed mean energy mix features
│   ├── df_means_pca.pkl                          # PCA-transformed multi-period means features
│   ├── pca_diff.pkl                              # Fitted PCA model (differences)
│   ├── pca_dynamics.pkl                          # Fitted PCA model (dynamics)
│   ├── pca_mean.pkl                              # Fitted PCA model (mean)
│   ├── pca_means.pkl                             # Fitted PCA model (means)
│   ├── scaler_diff.pkl                           # Fitted scaler (differences)
│   ├── scaler_dynamics.pkl                       # Fitted scaler (dynamics)
│   ├── scaler_mean.pkl                           # Fitted scaler (mean)
│   └── scaler_means.pkl                          # Fitted scaler (means)
├── notebooks/
│   ├── 01_data_preparation.ipynb                 # Data cleaning, panel filtering, and export
│   ├── 02_eda.ipynb                              # Simplex checks, pre/post-2016 & OECD comparisons, correlations
│   ├── 03_pca.ipynb                              # Principal Component Analysis across 4 feature representations
│   ├── 04_clustering.ipynb                       # K-Means and Ward hierarchical clustering & stability analysis
│   ├── 05_forecasting.ipynb                      # Compositional forecasting (GPR & Ridge), evaluation, and 2026–2030 projections
│   ├── diagnostic_gpr_h1.tex                     # LaTeX diagnostic table for 1-step-ahead GPR
│   ├── forecast_2025_2030.pkl                    # Forecast output copy in notebooks directory
│   ├── tableau_macro_variables.png               # Summary table figure of macroeconomic variables
│   └── fig/                                      # Generated figures, maps, HTML tables, and LaTeX tables
│       ├── comparaison_4_pca.png
│       ├── correlation_all.png
│       ├── correlation_diff.png
│       ├── correlation_non_oecd.png
│       ├── correlation_oecd.png
│       ├── countries_by_cluster_group_table.html
│       ├── countries_by_cluster_group_table.png
│       ├── cumulative_variance_comparison.png
│       ├── electricity_demand_evolution.pdf
│       ├── electricity_demand_evolution.png
│       ├── energy_mix_changes_bar.png
│       ├── energy_mix_cluster_1.png
│       ├── energy_mix_cluster_2.png
│       ├── energy_mix_cluster_3.png
│       ├── energy_mix_trends_oecd.png
│       ├── forecast_Brazil.png
│       ├── forecast_China.png
│       ├── forecast_France.png
│       ├── forecast_Germany.png
│       ├── forecast_Israel.png
│       ├── forecast_United_States.png
│       ├── forecast_vs_persistence.png
│       ├── heatmap_correlations.png
│       ├── hierarchical_energy_dynamics.png
│       ├── hierarchical_mean_energy_mix.png
│       ├── map_clusters.html
│       ├── map_clusters.png
│       ├── mix_energetique_2026-2030_—_ocde_vs_non-ocde.png
│       ├── mix_energetique_2026-2030_—_par_cluster_de_trajectoire.png
│       ├── pca_loadings_heatmap.pdf
│       ├── pca_mean_loadings_heatmap.pdf
│       ├── pca_mean_loadings_heatmap.png
│       ├── period_changes_table.png
│       ├── proportion_within_group_cluster_ward.html
│       ├── proportion_within_group_cluster_ward.png
│       ├── stability_countries_kmeans_ward.png
│       ├── tab_covariates.tex
│       ├── tab_kernels.tex
│       ├── tab_models.tex
│       └── tableau_macro_variables.png
└── src/
    ├── clustering_utils.py                       # Helper functions for clustering and cluster analysis
    └── forecasting_utils.py                      # CLR transforms, splits, leak-free PCA/clustering, GPR & Ridge models, evaluation & plots

Pipeline and Methodology

1. Data Preparation (notebooks/01_data_preparation.ipynb)

Filters the raw data/owid_energy.csv dataset to the 2000–2025 window.

Retains entities with at least 25 distinct observation years and zero missing values across primary energy share variables (*_energy_share_pct).

Excludes geographic and income aggregates to isolate national energy mixes.

Exports the cleaned panel dataset (46 countries, 1,196 country-year rows) to data/processed/df_analyse_c.pkl while preserving un-imputed missingness in auxiliary variables such as gdp (2023–2025).

2. Exploratory Data Analysis (notebooks/02_eda.ipynb)

Verifies compositional closure by inspecting how closely the nine primary energy share columns sum to $100\%$.

Compares pre-2016 (< 2016) and post-2016 (>= 2016) average energy mixes across the full sample as well as OECD (df_OCDE.pkl) vs. non-OECD (df_non_oecd.pkl) subsets.

Produces correlation heatmaps across levels and differences (correlation_all.png, correlation_diff.png, correlation_oecd.png, correlation_non_oecd.png).

3. Principal Component Analysis (notebooks/03_pca.ipynb)

Evaluates four distinct feature representations: mean energy mix (mean), multi-period means (means), first differences (diff), and energy dynamics (dynamics).

Saves fitted scalers, PCA objects, and transformed DataFrames in models/.

Compares cumulative explained variance (cumulative_variance_comparison.png), 4-PCA comparisons (comparaison_4_pca.png), and loadings heatmaps.

4. Clustering (notebooks/04_clustering.ipynb & src/clustering_utils.py)

Applies K-Means and Ward hierarchical clustering to group countries by energy mix structure and temporal dynamics.

Evaluates cluster assignment stability (stability_countries_kmeans_ward.png) and maps cluster memberships globally (map_clusters.html, map_clusters.png).

Exports cluster assignments and period profiles to data/processed/.

5. Compositional Forecasting (notebooks/05_forecasting.ipynb & src/forecasting_utils.py)

Because energy shares lie on a simplex (non-negative components summing to $100\%$), the forecasting pipeline operates in unconstrained space using the Centered Log-Ratio (CLR) transformation and maps predictions back to the simplex via the inverse CLR transformation.

Temporal Split: Training on 2001–2015, out-of-sample evaluation on 2016–2024, projection anchor at 2025, and multi-horizon forecasts for 2026–2030.

Leak-Free Feature Engineering: Slope-difference, PCA, and clustering features are fitted strictly on the training period (2001–2015).

Models: Standard and residual formulations of Gaussian Process Regression (GPR) and Ridge Regression, benchmarked against persistence (forecast_vs_persistence.png).

Diagnostics & Outputs: Generates LaTeX summary tables (diagnostic_gpr_h1.tex, tab_covariates.tex, tab_kernels.tex, tab_models.tex), country-level forecasts (Brazil, China, France, Germany, Israel, United States), and group-level projections for OECD vs. non-OECD and trajectory clusters.

Setup and Reproducibility

Clone the repository and checkout the final branch

git clone https://github.com/hadri1-bisch/Advanced-Data-Analysis.git
cd Advanced-Data-Analysis
git checkout final

Create a virtual environment and install dependencies

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

Run the notebooks in sequence

jupyter notebook

Execute 01_data_preparation.ipynb through 05_forecasting.ipynb in order.

Data Source and Reference

Dataset: Our World in Data, Energy Dataset (data/owid_energy.csv).

Repository Branch: https://github.com/hadri1-bisch/Advanced-Data-Analysis/tree/final.