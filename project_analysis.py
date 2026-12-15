import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

plt.rcParams["figure.figsize"] = (9, 5.5)
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
sns.set_theme(style="whitegrid")


def main():
    os.makedirs("outputs", exist_ok=True)
    df = pd.read_csv("data/random_smartphone_usage_dataset.csv")

    print("=== 1. PANORAMICA DATASET ===")
    print(f"Numero campioni: {len(df)} | Numero variabili: {df.shape[1]}")
    print("\nTipi di variabili e valori mancanti:")
    print(pd.DataFrame({"dtype": df.dtypes, "missing": df.isna().sum()}))

    # Feature engineering percettivo: rapporto tra aperture app e notifiche ricevute
    # (proxy di reattività vs abituazione/ignoramento degli avvisi)
    df["Response_Ratio"] = df["Daily_App_Opens"] / df["Notifications_Received"]

    features = [
        "Daily_Screen_Time_Min",
        "Daily_App_Opens",
        "Notifications_Received",
        "Battery_Used_%",
        "Response_Ratio",
    ]

    print("\n=== 2. STATISTICHE DESCRITTIVE (PRIMA DELLO SCALING) ===")
    print(df[features].describe().T[["min", "mean", "std", "max"]].round(2))

    # Grafico 1: Notifiche vs Aperture App colorato per Categoria App
    plt.figure(figsize=(8.5, 5.5))
    sns.scatterplot(
        data=df,
        x="Notifications_Received",
        y="Daily_App_Opens",
        hue="Primary_App_Category",
        size="Daily_Screen_Time_Min",
        sizes=(50, 260),
        alpha=0.85,
    )
    plt.title("Notifiche ricevute vs Aperture App per categoria", fontsize=13, fontweight="bold")
    plt.xlabel("Notifiche ricevute al giorno")
    plt.ylabel("Aperture app al giorno")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig("outputs/01_notifications_vs_opens.png", dpi=300)
    plt.close()

    # Grafico 2: Distribuzione notifiche per categoria d'app
    plt.figure(figsize=(8, 4.8))
    order = df.groupby("Primary_App_Category")["Notifications_Received"].median().sort_values(ascending=False).index
    sns.boxplot(data=df, x="Primary_App_Category", y="Notifications_Received", order=order, hue="Primary_App_Category", legend=False)
    plt.title("Distribuzione delle notifiche ricevute per categoria principale", fontsize=13, fontweight="bold")
    plt.xlabel("Categoria app principale")
    plt.ylabel("Notifiche ricevute al giorno")
    plt.tight_layout()
    plt.savefig("outputs/02_notifications_by_category.png", dpi=300)
    plt.close()

    # === 3. STANDARDIZZAZIONE Z-SCORE ===
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    # Valutazione K ottimale (Silhouette Score per K=2..6)
    print("\n=== 3. VALUTAZIONE NUMERO CLUSTER (SILHOUETTE SCORE) ===")
    sil_scores = {}
    for k in range(2, 7):
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels_tmp = km_tmp.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels_tmp)
        sil_scores[k] = sil
        print(f"K = {k} -> Silhouette Score = {sil:.4f}")

    # Applichiamo K = 3 per interpretabilità percettiva (3 prototipi di risposta agli stimoli)
    k_opt = 3
    kmeans = KMeans(n_clusters=k_opt, random_state=42, n_init=30)
    df["Cluster_ID"] = kmeans.fit_predict(X_scaled)

    # Assegniamo nomi interpretativi coerenti in base ai centroidi reali
    summary = df.groupby("Cluster_ID")[features].mean()
    # Il cluster con Response_Ratio più alta è "Iper-Reattivo / Sovraccarico"
    # Tra i restanti, quello con più notifiche è "Abituazione / Filtro Attenzionale"
    # L'altro è "Uso Selettivo / Basso Carico"
    sorted_by_resp = summary["Response_Ratio"].sort_values(ascending=False).index.tolist()
    c_hyper = sorted_by_resp[0]
    rem = sorted_by_resp[1:]
    c_hab = rem[0] if summary.loc[rem[0], "Notifications_Received"] >= summary.loc[rem[1], "Notifications_Received"] else rem[1]
    c_sel = [c for c in rem if c != c_hab][0]

    label_map = {
        c_hyper: "Iper-Reattivo (Sovraccarico)",
        c_hab: "Abituazione (Avvisi Ignorati)",
        c_sel: "Uso Selettivo (Basso Carico)",
    }
    df["Profilo_Percettivo"] = df["Cluster_ID"].map(label_map)

    print("\n=== 4. MEDIE PER PROFILO PERCETTIVO ===")
    print(df.groupby("Profilo_Percettivo")[features].mean().round(2))
    print("\nNumerosità per profilo:")
    print(df["Profilo_Percettivo"].value_counts())

    # === 5. IMPORTANZA DELLE VARIABILI (TEST ANOVA F-STATISTIC) ===
    anova_rows = []
    groups = [group for _, group in df.groupby("Profilo_Percettivo")]
    for col in features:
        f_stat, p_val = stats.f_oneway(*(g[col].values for g in groups))
        anova_rows.append({"Variabile": col, "F_stat": f_stat, "p_value": p_val})
    anova_df = pd.DataFrame(anova_rows).sort_values("F_stat", ascending=False)

    print("\n=== 5. IMPORTANZA VARIABILI NELLA SEPARAZIONE DEI CLUSTER (ANOVA) ===")
    print(anova_df.round(4))

    plt.figure(figsize=(8.5, 4.8))
    ax = sns.barplot(data=anova_df, y="Variabile", x="F_stat", hue="Variabile", legend=False)
    for idx, row in enumerate(anova_df.itertuples()):
        ax.text(row.F_stat + 0.3, idx, f"F = {row.F_stat:.2f} (p = {row.p_value:.4f})", va="center", fontsize=9.5)
    plt.xlim(0, anova_df["F_stat"].max() * 1.35)
    plt.title("Importanza delle variabili nella separazione dei profili (ANOVA)", fontsize=12, fontweight="bold")
    plt.xlabel("F-Statistic")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig("outputs/03_anova_feature_importance.png", dpi=300)
    plt.close()

    # === 6. VISUALIZZAZIONE 2D DEI CLUSTER TRAMITE PCA ===
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    df["PC1"] = coords[:, 0]
    df["PC2"] = coords[:, 1]
    var_exp = pca.explained_variance_ratio_ * 100

    plt.figure(figsize=(8.5, 5.5))
    sns.scatterplot(
        data=df,
        x="PC1",
        y="PC2",
        hue="Profilo_Percettivo",
        style="Profilo_Percettivo",
        s=110,
        alpha=0.9,
    )
    for row in df.itertuples():
        plt.text(row.PC1 + 0.06, row.PC2 + 0.04, f"U{row.User_ID}", fontsize=8, alpha=0.75)
    plt.title(
        f"Mappa PCA dei Profili Percettivi (Varianza spiegata: {var_exp[0]:.1f}% + {var_exp[1]:.1f}%)",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel(f"PC1 ({var_exp[0]:.1f}%)")
    plt.ylabel(f"PC2 ({var_exp[1]:.1f}%)")
    plt.legend(title="Profilo Percettivo", frameon=True)
    plt.tight_layout()
    plt.savefig("outputs/04_pca_clusters.png", dpi=300)
    plt.close()

    # Salviamo anche il dataset arricchito con i cluster
    df.to_csv("outputs/smartphone_usage_clustered.csv", index=False)
    print("\nAnalisi completata! Grafici salvati nella cartella 'outputs/'.")


if __name__ == "__main__":
    main()
