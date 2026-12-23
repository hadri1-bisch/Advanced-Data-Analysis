# imports (une seule fois, en haut)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score, silhouette_samples,
    calinski_harabasz_score, davies_bouldin_score,
    adjusted_rand_score,
)
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster, cophenet
from scipy.spatial.distance import pdist

# ============================================
# PRÉTRAITEMENT COMPOSITIONNEL : zéros + CLR + lissage
# ============================================

def multiplicative_replacement(df, cols, delta_frac=0.65):
    """Imputation des zéros (Martín-Fernández et al., 2003), somme=100% préservée."""
    X = df[cols].copy().astype(float)
    kappa = X.sum(axis=1)
    delta_col = X.where(X > 0).min() * delta_frac
    zero_mask = (X == 0)
    sum_delta = zero_mask.mul(delta_col, axis=1).sum(axis=1)

    X_repl = X.copy()
    for col in cols:
        X_repl[col] = np.where(
            zero_mask[col],
            delta_col[col],
            X[col] * (kappa - sum_delta) / kappa
        )
    return X_repl
# ============================================
def variation_moyenne(df, share_cols, poids=None):
    def moyenne(d):
        w = None if poids is None else d[poids]
        return pd.Series(np.average(d[share_cols], weights=w, axis=0), index=share_cols)

    avant = moyenne(df[df["year"] <= 2015])
    apres = moyenne(df[df["year"] >= 2016])
    return apres - avant


def tableau_variations(df, share_cols):
    variations = pd.DataFrame({
        (groupe, ponderation): variation_moyenne(df[df["is_oecd"] == statut], share_cols, poids)
        for groupe, statut in [("OECD", True), ("Non-OECD", False)]
        for ponderation, poids in [("simple", None), ("weighted", "total_energy_twh")]
    })
    return variations.round(2)

# ============================================
# ============================================
def clr_transform(df, cols):
    """Log-ratio centré (Aitchison, 1986)."""
    log_X = np.log(df[cols])
    geo_mean_log = log_X.mean(axis=1)
    return log_X.sub(geo_mean_log, axis=0)



# ============================================================
# Pente (tendance linéaire) des shares, calculée uniquement sur 2000-2015
# ============================================================
def calcul_pente(sous_df, col):
    valid = sous_df[["year", col]].dropna()

    if len(valid) < 2:
        return np.nan

    return np.polyfit(valid["year"], valid[col], 1)[0]

# ============================================================
# SÉLECTION DU NOMBRE DE CLUSTERS PAR BIC
# ============================================================



def bic_selection(
    X,
    label,
    k_range=range(2, 9),
    covariance_types=("diag", "tied")
):
    results = []

    for cov_type in covariance_types:
        for k in k_range:

            gmm = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                random_state=42,
                n_init=10
            )

            gmm.fit(X)

            results.append({
                "covariance_type": cov_type,
                "n_clusters": k,
                "bic": gmm.bic(X),
                "aic": gmm.aic(X)
            })

    df_results = pd.DataFrame(results)

    # Visualisation du BIC
    plt.figure(figsize=(10, 6))

    for cov_type in covariance_types:
        subset = df_results[
            df_results["covariance_type"] == cov_type
        ]

        plt.plot(
            subset["n_clusters"],
            subset["bic"],
            marker="o",
            label=f"Covariance = {cov_type}"
        )

    plt.xlabel("Nombre de clusters (k)")
    plt.ylabel("BIC (plus bas = meilleur)")
    plt.title(f"Sélection du nombre de clusters par BIC — {label}")
    plt.legend()
    plt.tight_layout()
    plt.show()

    best_row = df_results.loc[df_results["bic"].idxmin()]

    print(f"--- {label} : meilleure combinaison ---")
    display(best_row.to_frame().T)

    return df_results

# ============================================================
# INSPECTION DES COURBES BIC
# ============================================================

def inspect_bic_curve(df_results, label):

    print(f"--- {label} : BIC par k ---")

    # Meilleur type de covariance pour chaque k
    best_per_k = (
        df_results.loc[
            df_results.groupby("n_clusters")["bic"].idxmin()
        ]
        .sort_values("n_clusters")
        .copy()
    )

    # Gain relatif du BIC par rapport au k précédent (corrigé sur une ligne propre)
    best_per_k["bic_gain_pct"] = (
        (best_per_k["bic"].shift() - best_per_k["bic"]) / best_per_k["bic"].shift().abs()
    ) * 100

    print(
        best_per_k[
            [
                "n_clusters",
                "covariance_type",
                "bic",
                "bic_gain_pct"
            ]
        ].round(2)
    )

    return best_per_k
# ============================================================
# ANALYSE DES TAILLES DE CLUSTERS
# ============================================================

def cluster_sizes_for_k(X, k, cov_type):

    gmm = GaussianMixture(
        n_components=k,
        covariance_type=cov_type,
        random_state=42,
        n_init=10
    )

    labels = gmm.fit_predict(X)

    sizes = pd.Series(labels).value_counts().sort_index()

    print(f"k={k} ({cov_type}) : tailles des clusters = {sizes.tolist()}")

    if sizes.min() <= 2:
        print("  ⚠️ Cluster(s) de taille ≤ 2 — possible sur-segmentation / overfitting")

    return pd.Series(labels, index=X.index)

# ============================================================
# AFFICHAGE DES CLUSTERS GMM
# ============================================================

def best_cov_non_degenerate(results, X, k, min_size=3):
    candidates = results[results["n_clusters"] == k].sort_values("bic")
    for _, row in candidates.iterrows():
        gmm_try = GaussianMixture(
            n_components=k,
            covariance_type=row["covariance_type"],
            random_state=42,
            n_init=10
        )
        labels_try = gmm_try.fit_predict(X)
        if pd.Series(labels_try).value_counts().min() >= min_size:
            return row["covariance_type"]
    return candidates.iloc[0]["covariance_type"]  # fallback si rien n'est propre
# ============================================================
# ============================================================
def show_clusters(X, k, cov_type, label):

    gmm = GaussianMixture(
        n_components=k,
        covariance_type=cov_type,
        random_state=42,
        n_init=10
    )

    labels = gmm.fit_predict(X)

    df_c = pd.DataFrame({
        "country": X.index,
        "cluster": labels
    }).sort_values(["cluster", "country"])

    print(f"\n========== {label} : k={k} ({cov_type}) ==========")

    for c in sorted(df_c["cluster"].unique()):
        pays = df_c[df_c["cluster"] == c]["country"].tolist()
        print(f"--- Cluster {c} ({len(pays)} pays) ---")
        print(pays)

    return df_c
# ============================================================
# SÉLECTION DU CLUSTERING PAR SILHOUETTE
# ============================================================

def best_k_by_silhouette(
    X,
    label,
    k_range=range(2, 9),
    covariance_types=("diag", "tied"),
    min_cluster_size=3
):

    results = []

    for cov_type in covariance_types:
        for k in k_range:

            gmm = GaussianMixture(
                n_components=k,
                covariance_type=cov_type,
                random_state=42,
                n_init=10
            )

            labels = gmm.fit_predict(X)

            sizes = pd.Series(labels).value_counts()
            degenerate = sizes.min() < min_cluster_size

            sil = silhouette_score(X, labels)

            results.append({
                "covariance_type": cov_type,
                "n_clusters": k,
                "silhouette": sil,
                "min_cluster_size": sizes.min(),
                "degenerate": degenerate
            })

    df_results = (
        pd.DataFrame(results)
        .sort_values("silhouette", ascending=False)
    )

    print(f"\n========== {label} : classement par silhouette ==========")
    print(df_results.round(3))

    valid = df_results[~df_results["degenerate"]]

    if not valid.empty:
        best = valid.iloc[0]
        print(
            f"\nMeilleure solution non dégénérée "
            f"(clusters ≥ {min_cluster_size} pays) :"
        )
        print(best.to_frame().T)
    else:
        print("\nAucune solution ne respecte la taille minimale.")
        best = df_results.iloc[0]

    return df_results, best

# ============================================================
# CLUSTERING HIÉRARCHIQUE
# ============================================================

from scipy.cluster.hierarchy import (
    dendrogram, linkage, fcluster, cophenet
)
from scipy.spatial.distance import pdist


def hierarchical_analysis(X, label, method="ward"):

    Z = linkage(X, method=method)

    # Corrélation cophénétique
    coph_corr, _ = cophenet(Z, pdist(X))

    print(
        f"--- {label} : corrélation cophénétique = "
        f"{coph_corr:.3f} ---"
    )

    # Dendrogramme
    fig = plt.figure(figsize=(14, 6))

    dendrogram(
        Z,
        labels=X.index.tolist(),
        leaf_rotation=90
    )

    plt.title(f"Dendrogramme ({method}) — {label}")
    plt.tight_layout()
    plt.show()

    # Silhouette pour différents k
    results = []

    for k in range(2, 9):

        labels_hc = fcluster(
            Z,
            k,
            criterion="maxclust"
        )

        sizes = pd.Series(labels_hc).value_counts()

        sil = silhouette_score(X, labels_hc)

        results.append({
            "k": k,
            "silhouette": sil,
            "min_cluster_size": sizes.min()
        })

    df_results = pd.DataFrame(results)

    print(f"\n--- {label} : silhouette par k ---")


    return Z, df_results, fig


# ============================================================
# AFFICHAGE DES CLUSTERS HIÉRARCHIQUES
# ============================================================

def show_hc_clusters(Z, X, k, label):

    labels_hc = fcluster(Z, k, criterion="maxclust")

    df_c = pd.DataFrame({
        "country": X.index,
        "cluster": labels_hc
    }).sort_values(["cluster", "country"])

    print(f"\n========== Hiérarchique {label} : k={k} ==========")

    for c in sorted(df_c["cluster"].unique()):
        pays = df_c[df_c["cluster"] == c]["country"].tolist()
        print(f"Cluster {c} ({len(pays)} pays):", pays)

    return df_c
# ============================================================
# COMPARAISON DES CLUSTERS GMM ET HIÉRARCHIQUES
# ============================================================

def print_clusters(labels, index, label):

    df_c = pd.DataFrame({
        "country": index,
        "cluster": labels
    }).sort_values(["cluster", "country"])

    print(f"\n--- {label} ---")

    for c in sorted(df_c["cluster"].unique()):
        pays = df_c[df_c["cluster"] == c]["country"].tolist()
        print(f"Cluster {c} ({len(pays)} pays): {pays}")

# ============================================================
# ============================================================
def subsampling_stability_hc(
    X,
    k,
    n_iter=200,
    sample_fraction=0.8,
    random_state=42
):
    rng = np.random.default_rng(random_state)
    n = X.shape[0]

    # Classification de référence
    Z_ref = linkage(X, method="ward")
    labels_ref = fcluster(
        Z_ref,
        k,
        criterion="maxclust"
    )

    ari_scores = []
    sample_size = int(n * sample_fraction)

    for _ in range(n_iter):

        # Tirage sans remise
        idx = rng.choice(n, size=sample_size, replace=False)
        X_sample = X.iloc[idx]

        # Classification sur le sous-échantillon
        Z_sample = linkage(X_sample, method="ward")
        labels_sample = fcluster(
            Z_sample,
            k,
            criterion="maxclust"
        )

        # Comparaison avec la partition de référence
        ari = adjusted_rand_score(
            labels_ref[idx],
            labels_sample
        )

        ari_scores.append(ari)

    print(f"ARI moyen : {np.mean(ari_scores):.3f}")
    print(f"Écart-type : {np.std(ari_scores):.3f}")
    print("ARI proche de 1 : forte stabilité des partitions.")

    return ari_scores


#ari_scores = subsampling_stability_hc(
    #X_combined,
    k=4
    #)
# ============================================================
# ============================================================
def per_country_stability(
    X,
    k,
    n_boot=200,
    random_state=42,
    sample_fraction=0.80
):
    rng = np.random.default_rng(random_state)

    n = X.shape[0]
    countries = X.index.tolist()

    # Classification de référence
    Z_ref = linkage(X, method="ward")
    labels_ref = pd.Series(
        fcluster(Z_ref, k, criterion="maxclust"),
        index=countries
    )

    stability_values = {
        country: []
        for country in countries
    }

    sample_size = max(
        k + 1,
        int(round(n * sample_fraction))
    )

    for _ in range(n_boot):

        # Sous-échantillonnage sans remise
        idx = rng.choice(n, size=sample_size, replace=False)
        X_sample = X.iloc[idx]
        sampled_countries = X_sample.index.tolist()

        # Classification du sous-échantillon
        Z_sample = linkage(X_sample, method="ward")
        labels_sample = pd.Series(
            fcluster(Z_sample, k, criterion="maxclust"),
            index=sampled_countries
        )

        # Référence limitée aux pays sélectionnés
        labels_ref_sample = labels_ref.loc[sampled_countries]

        for country in sampled_countries:

            ref_cluster = labels_ref_sample[country]
            sample_cluster = labels_sample[country]

            ref_members = set(
                labels_ref_sample[
                    labels_ref_sample == ref_cluster
                ].index
            )

            sample_members = set(
                labels_sample[
                    labels_sample == sample_cluster
                ].index
            )

            intersection = len(ref_members & sample_members)
            union = len(ref_members | sample_members)

            stability_values[country].append(
                intersection / union if union > 0 else np.nan
            )

    # Score moyen par pays
    stability = pd.Series({
        country: np.mean(scores)
        for country, scores in stability_values.items()
    }).sort_values()

    print("--- Pays les moins stables ---")
    print(stability.head(10))

    print("\n--- Pays les plus stables ---")
    print(stability.tail(10))

    return stability

# ------------------------------------------------------------
# FONCTION COMMUNE D'ÉVALUATION
# ------------------------------------------------------------

def evaluate_partition(X, labels):

    labels = np.asarray(labels)

    sizes = pd.Series(labels).value_counts().sort_index()

    n_clusters = len(sizes)

    if n_clusters < 2 or n_clusters >= len(X):
        return None

    return {
        "n_clusters_actual": n_clusters,

        "silhouette": silhouette_score(X, labels),

        "davies_bouldin": davies_bouldin_score(
            X, labels
        ),

        "min_size": sizes.min(),

        "max_size": sizes.max(),

        "mean_size": sizes.mean(),

        "std_size": sizes.std(),

        "largest_cluster_pct": (
            sizes.max() / len(X) * 100
        ),

        "cluster_distribution": (
            sizes.tolist()
        )
    }

def build_cluster_profiles(df_energy,candidate_models, energy_variables):

    profiles = []
    cluster_sizes = []

    for model_name, labels in candidate_models.items():

        # Préparation des affectations
        df_labels = labels.rename("cluster").rename_axis("country").reset_index()

        # Association des données énergétiques aux clusters
        df_merged = df_energy.merge(
            df_labels,
            left_index=True,
            right_on="country",
            how="inner"
        )

        # Moyennes des variables énergétiques par cluster
        profile = (
            df_merged
            .groupby("cluster")[energy_variables]
            .mean()
            .reset_index()
        )

        profile.insert(0, "model", model_name)

        profiles.append(profile)

        # Taille des clusters
        sizes = (
            df_merged
            .groupby("cluster")["country"]
            .nunique()
            .reset_index(name="n_countries")
        )

        sizes.insert(0, "model", model_name)

        cluster_sizes.append(sizes)

    return (
        pd.concat(profiles, ignore_index=True),
        pd.concat(cluster_sizes, ignore_index=True)
    )
###########
def stabilite_partition(X, partition, n_iter=100, fraction=0.80, random_state=42):
    """partition : fonction qui reçoit X et renvoie les groupes.
    Renvoie l'ARI moyen et l'indice de Jaccard moyen de chaque pays."""
    rng = np.random.default_rng(random_state)
    n = len(X)
    ref = np.asarray(partition(X))
    aris, somme, tirages = [], np.zeros(n), np.zeros(n)

    for _ in range(n_iter):
        idx = rng.choice(n, size=int(round(n * fraction)), replace=False)
        a, b = ref[idx], np.asarray(partition(X.iloc[idx]))
        aris.append(adjusted_rand_score(a, b))
        meme_a, meme_b = a[:, None] == a, b[:, None] == b
        somme[idx] += (meme_a & meme_b).sum(axis=1) / (meme_a | meme_b).sum(axis=1)
        tirages[idx] += 1

    return np.mean(aris), pd.Series(somme / tirages, index=X.index)


def test_permutation(groupes, clusters, n_perm=10000, random_state=42):
    """V de Cramér et p-valeur par permutation."""
    a = pd.factorize(np.asarray(groupes))[0]
    b = pd.factorize(np.asarray(clusters))[0]
    n, r, c = len(a), a.max() + 1, b.max() + 1
    attendu = np.outer(np.bincount(a), np.bincount(b)) / n

    def chi2(x):
        observe = np.bincount(x * c + b, minlength=r * c).reshape(r, c)
        return ((observe - attendu) ** 2 / attendu).sum()

    rng = np.random.default_rng(random_state)
    obs = chi2(a)
    p = (1 + sum(chi2(rng.permutation(a)) >= obs - 1e-12 for _ in range(n_perm))) / (n_perm + 1)
    return {"cramer_v": round(float(np.sqrt(obs / (n * (min(r, c) - 1)))), 3), "p_value": round(float(p), 4)}

# AI assistance: parts of this code were written or corrected with Claude (Anthropic),
# which was asked to review the analysis, fix errors, and propose replacement code.