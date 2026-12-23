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

# ============================================
# ============================================
def inverse_clr_row(clr_values):
    exp_vals = np.exp(clr_values)
    return exp_vals / exp_vals.sum() * 100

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
        gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=42)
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
    """Naïf contre GPR, par horizon. À l'horizon h, une cible de l'année t n'est évaluée
    que si l'année d'origine t-h est >= 2015, et toutes les variables datent de t-h."""
    results = []

    for h in horizons:
        d = df_panel.copy()
        d.loc[(d["split"] == "test") & (d["year"] - h < 2015), "split"] = "unused"

        par_pays = d.groupby("country")
        lag_h_cols = [f"{c}_lag{h}" for c in clr_cols]
        macro_h_cols = [f"{m}_lag{h}" for m in macro_vars]
        naive_h_cols = {c: f"pred_naive_h{h}_{c}" for c in share_cols}

        d[lag_h_cols] = par_pays[clr_cols].shift(h)
        if macro_vars:
            d[macro_h_cols] = par_pays[macro_vars].shift(h)
        d[list(naive_h_cols.values())] = par_pays[share_cols].shift(h)

        gpr_h_cols = train_and_predict_gpr(
            d, lag_h_cols + macro_h_cols + dyn_feature_cols, clr_cols, share_cols
        )
        naive_mae = mae_by_source(d, "test", naive_h_cols, share_cols)
        gpr_mae = mae_by_source(d, "test", gpr_h_cols, share_cols)

        for col in share_cols:
            results.append({
                "horizon": h, "source": col,
                "naive_mae": naive_mae[col], "gpr_mae": gpr_mae[col],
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
        gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=42)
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
        gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=42)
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

def tableau_parts(df, share_cols):
    """Dictionnaire {source: tableau année x pays}, chaque pays-année ramené à 100."""
    d = df.sort_values(["country", "year"]).copy()
    d[share_cols] = d[share_cols].div(d[share_cols].sum(axis=1), axis=0) * 100
    return {c: d.pivot(index="year", columns="country", values=c) for c in share_cols}


def prevision_persistance(df, share_cols, origine=2024, horizons=range(1, 7), fenetre=10, niveau=0.90):
    """Prévision ponctuelle : le mix de l'année d'origine (somme = 100).
    Intervalle : quantiles des variations réellement observées à h ans, tous pays réunis,
    sur les `fenetre` dernières origines connues, à l'échelle de la racine carrée de la part.
    Une source absente du mix à l'origine est supposée le rester."""
    parts = tableau_parts(df, share_cols)
    alpha = (1 - niveau) / 2
    lignes = []

    for h in horizons:
        bloc = {}
        for c in share_cols:
            p = parts[c]
            base = p.loc[origine]
            debuts = [a for a in p.index if origine - h - fenetre < a <= origine - h]
            avant = np.concatenate([p.loc[a].values for a in debuts])
            apres = np.concatenate([p.loc[a + h].values for a in debuts])
            present = avant > 0
            echelle = np.sqrt(np.maximum(avant[present], 0.1))
            bas, haut = np.quantile((apres - avant)[present] / echelle, [alpha, 1 - alpha])
            ampleur = np.sqrt(np.maximum(base, 0.1)) * (base > 0)
            bloc[c] = base
            bloc[f"{c}_low"] = (base + bas * ampleur).clip(0, 100)
            bloc[f"{c}_high"] = (base + haut * ampleur).clip(0, 100)
        lignes.append(pd.DataFrame(bloc).assign(year=origine + h, horizon=h).reset_index())

    return pd.concat(lignes, ignore_index=True)


def controle_couverture(df, share_cols, origines=range(2015, 2024), horizons=range(1, 7)):
    """Part des valeurs observées tombant dans l'intervalle, en se plaçant à chaque origine passée."""
    parts = tableau_parts(df, share_cols)
    derniere = int(df["year"].max())
    lignes = []
    for o in origines:
        hs = [h for h in horizons if o + h <= derniere]
        prev = prevision_persistance(df[df["year"] <= o], share_cols, origine=o, horizons=hs)
        for h in hs:
            f = prev[prev["horizon"] == h].set_index("country")
            for c in share_cols:
                y, actif = parts[c].loc[o + h], f[c] > 0
                dedans = (y >= f[f"{c}_low"]) & (y <= f[f"{c}_high"])
                lignes.append({
                    "horizon": h, "source": c, "coverage": dedans[actif].mean(),
                    "width": (f[f"{c}_high"] - f[f"{c}_low"])[actif].mean(),
                })
    return pd.DataFrame(lignes)

def comparer_tendances(df, share_cols, annees=10, horizons=range(1, 7)):
    """MAE de la persistance, de la tendance des 10 dernières années et de sa moitié."""
    parts = tableau_parts(df, share_cols)
    A = np.stack([parts[c].values for c in share_cols], axis=-1)
    an = parts[share_cols[0]].index.to_numpy()
    lignes = []
    for periode, ok in {
        "2010-2015": lambda o, h: o >= 2010 and o + h <= 2015,
        "2016-2024": lambda o, h: o >= 2015,
    }.items():
        for h in horizons:
            idx = [i for i in range(annees, len(an) - h) if ok(an[i], h)]
            if not idx:
                continue
            ligne = {"targets": periode, "horizon": h}
            for nom, k in {"Persistence": 0, "Trend": 1, "Half trend": 0.5}.items():
                err = []
                for i in idx:
                    q = np.clip(A[i] + k * h * (A[i] - A[i - annees]) / annees, 0, None)
                    q = q / q.sum(axis=-1, keepdims=True) * 100
                    err.append(np.abs(q - A[i + h]).mean())
                ligne[nom] = np.mean(err)
            lignes.append(ligne)
    return pd.DataFrame(lignes).set_index(["targets", "horizon"])


def plot_country_forecast(country, df, forecast, share_cols):
    hist = df[df["country"] == country].sort_values("year")
    fcst = forecast[forecast["country"] == country].sort_values("year")
    x = [hist["year"].iloc[-1], *fcst["year"]]

    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    for ax, col in zip(axes.flatten(), share_cols):
        dernier = hist[col].iloc[-1]
        ax.plot(hist["year"], hist[col], color="steelblue", label="Observed")
        ax.plot(x, [dernier, *fcst[col]], color="darkorange", linestyle="--", label="Persistence forecast")
        ax.fill_between(x, [dernier, *fcst[f"{col}_low"]], [dernier, *fcst[f"{col}_high"]],
                        color="darkorange", alpha=0.2, label="90% empirical interval")
        ax.set_title(col.replace("_energy_share_pct", "").replace("_", " ").capitalize())
        ax.set_ylim(0, max(1, ax.get_ylim()[1]))

    axes[0, 0].legend(fontsize=8)
    axes[1, 0].set_ylabel("Share of primary energy (%)")
    fig.suptitle(f"Energy mix: {country} (observed 2000-2024, forecast 2025-2030)")
    plt.tight_layout()
    plt.savefig(f"fig/forecast_{country.replace(' ', '_')}.png", dpi=300, bbox_inches="tight")
    plt.show()

    # AI assistance: parts of this code were written or corrected with Claude (Anthropic),
# which was asked to review the analysis, fix errors, and propose replacement code.