from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.special import softmax
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from clustering_utils import multiplicative_replacement, clr_transform, calcul_pente

def extrapolate_macro(df, country_col, year_col, value_col, forecast_years):
    forecasts = []

    for country, g in df.groupby(country_col):
        g = g[[year_col, value_col]].dropna()

        if len(g) < 2:
            continue  # pas assez de points pour une tendance

        slope, intercept = np.polyfit(g[year_col], g[value_col], 1)

        for year in forecast_years:
            pred = slope * year + intercept
            forecasts.append({
                country_col: country,
                year_col: year,
                value_col: max(pred, 0)  # borne physique : pas de valeurs négatives
            })

    return pd.DataFrame(forecasts)
# ============================================
# ============================================
def inverse_clr_row(clr_values):
    exp_vals = np.exp(clr_values)
    return exp_vals / exp_vals.sum() * 100
# ============================================
# ============================================
# ============================================
# ============================================
# ============================================
# ============================================
# ============================================
# ============================================
def build_df_panel(df_analyse_c, share_cols, clr_cols):
    """CLR + lags + colonne split. Pas de suppression de lignes :
    l'année 2000 est gardée (split='unused') pour pouvoir calculer les pentes."""
    df_panel = df_analyse_c.sort_values(["country", "year"]).reset_index(drop=True).copy()

    df_panel[share_cols] = multiplicative_replacement(df_panel, share_cols)
    df_panel[clr_cols] = clr_transform(df_panel, share_cols)

    lag_cols = [f"{c}_lag1" for c in clr_cols]
    df_panel[lag_cols] = df_panel.groupby("country")[clr_cols].shift(1)

    for col in share_cols:
        df_panel[f"pred_naive_{col}"] = df_panel.groupby("country")[col].shift(1)

    conditions = [
        df_panel["year"].between(2001, 2015),
        df_panel["year"].between(2016, 2024),
        df_panel["year"] == 2025,
    ]
    df_panel["split"] = np.select(conditions, ["train", "test", "future"], default="unused")

    return df_panel, lag_cols


def mae_by_source(df, split, pred_cols, share_cols):
    """Fonction UNIQUE de calcul de MAE, réutilisée partout. pred_cols: dict {share_col: pred_col_name}."""
    sub = df[df["split"] == split] if split in df["split"].unique() else df
    out = {}
    for col in share_cols:
        pred_col = pred_cols[col]
        valid = sub[[col, pred_col]].dropna()
        out[col] = (valid[col] - valid[pred_col]).abs().mean()
    return pd.Series(out, name=f"MAE_{split}")


def build_dynamics_features_leakfree(df_panel, clr_cols_pca, var_threshold=0.80):
    early = df_panel[df_panel["year"].between(2000, 2007)]
    late = df_panel[df_panel["year"].between(2008, 2015)]

    slope_early = early.groupby("country").apply(
        lambda g: pd.Series({f"{c}_early": calcul_pente(g, c) for c in clr_cols_pca})
    )
    slope_late = late.groupby("country").apply(
        lambda g: pd.Series({f"{c}_late": calcul_pente(g, c) for c in clr_cols_pca})
    )

    X_slope_diff = pd.DataFrame(index=slope_early.index)
    for c in clr_cols_pca:
        X_slope_diff[f"{c}_diff_slope"] = slope_late[f"{c}_late"] - slope_early[f"{c}_early"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_slope_diff)

    pca = PCA()
    pca.fit(X_scaled)
    var_cum = np.cumsum(pca.explained_variance_ratio_)
    nb_pc = int(np.argmax(var_cum >= var_threshold) + 1)

    print("Variance cumulée par PC :", (var_cum * 100).round(2).tolist())
    print(f"Nombre de composantes retenues (seuil {var_threshold:.0%}) : {nb_pc}")

    scores = pca.transform(X_scaled)[:, :nb_pc]
    pca_scores = pd.DataFrame(
        scores, index=X_slope_diff.index, columns=[f"dyn_pc{i+1}" for i in range(nb_pc)]
    )

    Z = linkage(X_scaled, method="ward")
    pca_scores["cluster_forecast_only"] = fcluster(Z, t=3, criterion="maxclust")

    print("Tailles de clusters (features internes, non comparables à RQ1) :", pca_scores["cluster_forecast_only"].value_counts().sort_index().to_dict())
    

    return pca_scores


def merge_country_features(df_panel, pca_scores):
    dyn_pc_cols = [c for c in pca_scores.columns if c.startswith("dyn_pc")]
    cluster_onehot = pd.get_dummies(pca_scores["cluster_forecast_only"], prefix="cluster_lf")
    country_features = pca_scores[dyn_pc_cols].join(cluster_onehot)
    df_panel = df_panel.merge(country_features, left_on="country", right_index=True, how="left")
    return df_panel, list(country_features.columns)


def train_and_predict_gpr(df_panel, feature_cols, clr_cols, share_cols, train_split="train", test_split="test"):
    """Entraîne un GPR indépendant par source (en CLR), prédit sur test_split,
    retransforme en %, retourne un dict {share_col: pred_col_name} et modifie df_panel en place."""
    train = df_panel[df_panel["split"] == train_split].dropna(subset=feature_cols + clr_cols)
    test = df_panel[df_panel["split"] == test_split].dropna(subset=feature_cols)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_test = scaler.transform(test[feature_cols])

    pred_clr_matrix = np.zeros((len(test), len(clr_cols)))

    for i, clr_col in enumerate(clr_cols):
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
        gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=42)
        gpr.fit(X_train, train[clr_col])
        pred_clr_matrix[:, i] = gpr.predict(X_test)

    pred_pct_matrix = softmax(pred_clr_matrix, axis=1) * 100

    pred_cols = {}
    for i, col in enumerate(share_cols):
        pred_col = f"pred_gpr_{col}"
        df_panel.loc[test.index, pred_col] = pred_pct_matrix[:, i]
        pred_cols[col] = pred_col

    return pred_cols


def horizon_decomposition(df_panel, dyn_feature_cols, share_cols, clr_cols, macro_vars, horizons=range(1, 7)):
    results = []

    for h in horizons:
        lag_h_cols = [f"{c}_lag{h}" for c in clr_cols]
        naive_h_cols = {}

        for col, clr_col in zip(share_cols, clr_cols):
            df_panel[f"{clr_col}_lag{h}"] = df_panel.groupby("country")[clr_col].shift(h)
            naive_col = f"pred_naive_h{h}_{col}"
            df_panel[naive_col] = df_panel.groupby("country")[col].shift(h)
            naive_h_cols[col] = naive_col

        feature_cols_h = lag_h_cols + macro_vars + dyn_feature_cols

        gpr_h_cols = train_and_predict_gpr(df_panel, feature_cols_h, clr_cols, share_cols)

        naive_mae = mae_by_source(df_panel, "test", naive_h_cols, share_cols)
        gpr_mae = mae_by_source(df_panel, "test", gpr_h_cols, share_cols)

        for col in share_cols:
            results.append({
                "horizon": h,
                "source": col,
                "naive_mae": naive_mae[col],
                "gpr_mae": gpr_mae[col],
            })

    return pd.DataFrame(results)

def train_and_predict_gpr_residual(df_panel, feature_cols, clr_cols, share_cols, lag_suffix="_lag1", train_split="train", test_split="test"):
    """Comme train_and_predict_gpr, mais le GPR prédit le résidu (delta par rapport au lag)
    plutôt que la valeur brute. pred_clr = lag + delta_prédit."""
    train = df_panel[df_panel["split"] == train_split].dropna(subset=feature_cols + clr_cols)
    test = df_panel[df_panel["split"] == test_split].dropna(subset=feature_cols)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_test = scaler.transform(test[feature_cols])

    pred_clr_matrix = np.zeros((len(test), len(clr_cols)))

    for i, clr_col in enumerate(clr_cols):
        lag_col = f"{clr_col}{lag_suffix}"

        y_train_delta = train[clr_col] - train[lag_col]

        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
        gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=42)
        gpr.fit(X_train, y_train_delta)

        pred_delta = gpr.predict(X_test)
        pred_clr_matrix[:, i] = test[lag_col].values + pred_delta

    pred_pct_matrix = softmax(pred_clr_matrix, axis=1) * 100

    pred_cols = {}
    for i, col in enumerate(share_cols):
        pred_col = f"pred_gpr_residual_{col}"
        df_panel.loc[test.index, pred_col] = pred_pct_matrix[:, i]
        pred_cols[col] = pred_col

    return pred_cols

from sklearn.linear_model import Ridge

def diagnose_gpr_kernels(df_panel, feature_cols, clr_cols, train_split="train"):
    """Entraîne un GPR par source et affiche les hyperparamètres appris du kernel.
    Si WhiteKernel domine (noise_level élevé face au signal du RBF), le GPR a
    essentiellement appris à prédire une constante/moyenne -> pas de signal exploité."""
    train = df_panel[df_panel["split"] == train_split].dropna(subset=feature_cols + clr_cols)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])

    diagnostics = []
    for clr_col in clr_cols:
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
        gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=42)
        gpr.fit(X_train, train[clr_col])

        learned = gpr.kernel_
        diagnostics.append({
            "source": clr_col,
            "kernel_appris": str(learned),
            "log_marginal_likelihood": gpr.log_marginal_likelihood_value_,
        })

    df_diag = pd.DataFrame(diagnostics)
    print(df_diag.to_string(index=False))
    return df_diag


def train_and_predict_linear_residual(df_panel, feature_cols, clr_cols, share_cols, lag_suffix="_lag1", train_split="train", test_split="test", alpha=1.0):
    """Alternative hybride plus simple que le GPR : régression Ridge sur le résidu
    (delta par rapport au lag) au lieu du GPR. Teste si la flexibilité du GPR nuit
    plus qu'elle n'aide sur ce volume de données."""
    train = df_panel[df_panel["split"] == train_split].dropna(subset=feature_cols + clr_cols)
    test = df_panel[df_panel["split"] == test_split].dropna(subset=feature_cols)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feature_cols])
    X_test = scaler.transform(test[feature_cols])

    pred_clr_matrix = np.zeros((len(test), len(clr_cols)))

    for i, clr_col in enumerate(clr_cols):
        lag_col = f"{clr_col}{lag_suffix}"
        y_train_delta = train[clr_col] - train[lag_col]

        model = Ridge(alpha=alpha, random_state=42)
        model.fit(X_train, y_train_delta)

        pred_delta = model.predict(X_test)
        pred_clr_matrix[:, i] = test[lag_col].values + pred_delta

    pred_pct_matrix = softmax(pred_clr_matrix, axis=1) * 100

    pred_cols = {}
    for i, col in enumerate(share_cols):
        pred_col = f"pred_linear_residual_{col}"
        df_panel.loc[test.index, pred_col] = pred_pct_matrix[:, i]
        pred_cols[col] = pred_col

    return pred_cols

SELECTED_MODELS = {
    "coal_energy_share_pct": "naive",
    "oil_energy_share_pct": "naive",
    "gas_energy_share_pct": "naive",
    "nuclear_energy_share_pct": "naive",
    "hydro_energy_share_pct": "naive",
    "wind_energy_share_pct": "naive",
    "solar_energy_share_pct": "gpr_residual_lag",
    "biofuels_energy_share_pct": "naive",
    "other_renewables_including_bioenergy_energy_share_pct": "naive",
}


def fit_final_models_multihorizon(df_panel, share_cols, clr_cols, selected_models, horizons=range(1, 6), min_country_samples=5):
    """Pour chaque horizon h (1 à 5 ans), construit directement la distribution empirique
    du changement réel observé à h années - pas de composition récursive."""
    final_models = {h: {} for h in horizons}

    for h in horizons:
        for col, clr_col in zip(share_cols, clr_cols):
            lag_h_col = f"{clr_col}_lag{h}"
            if lag_h_col not in df_panel.columns:
                df_panel[lag_h_col] = df_panel.groupby("country")[clr_col].shift(h)
            
                # Modèle final (déployé) ré-entraîné sur une fenêtre plus large que celle
                # utilisée pour la comparaison naïf/GPR (train <= 2015) : une fois la
                # sélection de modèle terminée, il n'y a plus de "futur" à protéger, donc
                # on maximise l'information disponible (2015-2025) pour la prévision réelle.

            sub = df_panel[(df_panel["year"] >= 2015) & df_panel[clr_col].notna() & df_panel[lag_h_col].notna()][["country", clr_col, lag_h_col]]
            if selected_models[col] == "naive":
                sub = sub.copy()
                sub["delta"] = sub[clr_col] - sub[lag_h_col]
                global_pool = sub["delta"].values
                delta_by_country = {}
                for country, g in sub.groupby("country"):
                    vals = g["delta"].values
                    delta_by_country[country] = vals if len(vals) >= min_country_samples else global_pool
                final_models[h][col] = {"type": "naive", "delta_by_country": delta_by_country, "global_pool": global_pool}

            elif selected_models[col] == "gpr_residual_lag":
                X = sub[[lag_h_col]].values
                y_delta = (sub[clr_col] - sub[lag_h_col]).values

                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)

                kernel = ConstantKernel(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
                gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=5, random_state=42)
                gpr.fit(X_scaled, y_delta)

                final_models[h][col] = {"type": "gpr_residual_lag", "model": gpr, "scaler": scaler}

    return final_models


def forecast_multihorizon(df_panel, share_cols, clr_cols, final_models, forecast_years=range(2026, 2031), n_samples=500, random_state=42):
    """Prévision DIRECTE par horizon (pas récursive) : chaque année 2025+h est prédite
    indépendamment à partir de 2025, en utilisant la distribution empirique du changement
    réel à h années. Élimine l'explosion de variance de la composition récursive."""
    rng = np.random.default_rng(random_state)

    start = df_panel[df_panel["year"] == 2025].set_index("country")[clr_cols]
    countries = start.index.tolist()

    rows = []
    for h, year in zip(range(1, len(list(forecast_years)) + 1), forecast_years):
        for country in countries:
            base = np.tile(start.loc[country].values.astype(float), (n_samples, 1))

            for j, (col, clr_col) in enumerate(zip(share_cols, clr_cols)):
                info = final_models[h][col]

                if info["type"] == "naive":
                    deltas = rng.choice(info["delta_by_country"].get(country, info["global_pool"]), size=n_samples, replace=True)
                else:
                    lag_scaled = info["scaler"].transform(base[:, j].reshape(-1, 1))
                    mean_delta, std_delta = info["model"].predict(lag_scaled, return_std=True)
                    deltas = rng.normal(mean_delta, std_delta)

                base[:, j] = base[:, j] + deltas

            pct_samples = softmax(base, axis=1) * 100

            row = {"country": country, "year": year}
            for j, col in enumerate(share_cols):
                row[f"{col}_p5"] = np.percentile(pct_samples[:, j], 5)
                row[f"{col}_p50"] = np.percentile(pct_samples[:, j], 50)
                row[f"{col}_p95"] = np.percentile(pct_samples[:, j], 95)
            rows.append(row)

    return pd.DataFrame(rows)




def plot_country_forecast(country, df_panel, forecast_2030, share_cols):
    hist = df_panel[(df_panel["country"] == country) & (df_panel["year"] <= 2025)]
    fcst = forecast_2030[forecast_2030["country"] == country].sort_values("year")

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    axes = axes.flatten()

    for i, col in enumerate(share_cols):
        ax = axes[i]
        ax.plot(hist["year"], hist[col], color="steelblue", label="Historique")
        ax.plot(fcst["year"], fcst[f"{col}_p50"], color="darkorange", label="Prévision (médiane)")
        ax.fill_between(fcst["year"], fcst[f"{col}_p5"], fcst[f"{col}_p95"], color="darkorange", alpha=0.2, label="Intervalle 90%")
        ax.set_title(col.replace("_energy_share_pct", ""))
        ax.set_ylim(bottom=0)

    axes[0].legend(fontsize=8)
    fig.suptitle(f"Mix énergétique — {country} (historique + prévision 2026-2030)")
    plt.tight_layout()
    plt.show()


    
def aggregate_forecast_by_group(df_panel, forecast_2030, share_cols, group_series, weight_col="total_energy_twh"):
    """group_series : pd.Series indexée par country, donnant le groupe (cluster, is_oecd, etc.).
    Agrégation pondérée par la consommation totale d'énergie 2025."""
    weights_2025 = df_panel[df_panel["year"] == 2025].set_index("country")[weight_col]

    merged = forecast_2030.merge(weights_2025.rename("weight"), left_on="country", right_index=True, how="left")
    merged["group"] = merged["country"].map(group_series)

    rows = []
    for (year, group), g in merged.groupby(["year", "group"]):
        row = {"year": year, "group": group, "n_countries": g["country"].nunique()}
        for col in share_cols:
            row[col] = np.average(g[f"{col}_p50"], weights=g["weight"])
        rows.append(row)

    return pd.DataFrame(rows)


def plot_group_comparison(agg_forecast, share_cols, group_col="group", title="Comparaison par groupe"):
    groups = agg_forecast[group_col].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(groups)))

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    axes = axes.flatten()

    for i, col in enumerate(share_cols):
        ax = axes[i]
        for g, color in zip(groups, colors):
            sub = agg_forecast[agg_forecast[group_col] == g].sort_values("year")
            ax.plot(sub["year"], sub[col], marker="o", color=color, label=str(g))
        ax.set_title(col.replace("_energy_share_pct", ""))
        ax.set_ylim(bottom=0)

    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()