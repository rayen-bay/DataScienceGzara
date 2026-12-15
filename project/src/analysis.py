"""Phase 9 : tests contrôlés par événement (Q1/Q2), utilisateurs influents (Q3),
détecteur d'anomalies (score de suspicion), explication et erreurs de la tâche A."""
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src import models as M
from src import tasks as T
from src.utils import get_logger

log = get_logger("analysis")
P = config.DATA_PROCESSED
REPORTS = config.FIG_DIR.parent
METRICS = ["cascade_size", "depth", "width", "duration_s", "n_users", "n_replies_w5", "n_replies_w60"]
MIN_N = 5


def load():
    df = M.load_data()
    th = pd.read_parquet(P / "threads.parquet")[["thread_id", "cascade_size", "depth", "width",
                                                 "duration_s", "n_users", "is_partial"]]
    return df.merge(th, on="thread_id", how="left", validate="1:1")


def bh(p):
    """Correction Benjamini-Hochberg."""
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    n, q, prev = len(p), np.empty(len(p)), 1.0
    for i, idx in enumerate(np.argsort(p)[::-1]):
        prev = min(prev, p[idx] * n / (n - i))
        q[idx] = prev
    return q


# ------------------------------------------------------------ Q1 / Q2
def pair_test(d, col, a="True", b="False"):
    """True vs False DANS chaque événement, puis combinaison (Stouffer pondéré). AUC > 0.5 : True > False."""
    aucs, p1s, ws, wa = [], [], [], []
    for _, g in d.groupby("event"):
        x, y = g.loc[g["label"] == a, col], g.loc[g["label"] == b, col]
        if len(x) < MIN_N or len(y) < MIN_N:
            continue
        u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
        aucs.append(u / (len(x) * len(y)))
        p1s.append(stats.mannwhitneyu(x, y, alternative="greater").pvalue)
        ws.append(np.sqrt(len(x) + len(y)))
        wa.append(len(x) * len(y))
    if not aucs:
        return np.nan, np.nan, 0, 0
    p = np.clip(p1s, 1e-12, 1 - 1e-12)
    pc = stats.combine_pvalues(p, method="stouffer", weights=ws).pvalue
    return float(np.average(aucs, weights=wa)), float(2 * min(pc, 1 - pc)), len(aucs), int(np.sum(np.array(aucs) > .5))


def kruskal_within(d, col):
    ok = [e for e, g in d.groupby("event") if (g["label"].value_counts() >= MIN_N).sum() >= 2]
    s = d[d["event"].isin(ok)]
    groups = [g[col + "_pr"].values for _, g in s.groupby("label")]
    p = stats.kruskal(*groups).pvalue if len(groups) >= 2 else np.nan
    return p, s.groupby("label")[col + "_pr"].mean()


def q12(df):
    rum = df[df["is_rumour"]].copy()
    rows = []
    for m in METRICS:
        rum[m + "_pr"] = rum.groupby("event")[m].rank(pct=True)
        auc, p, ne, nup = pair_test(rum, m)
        auc_c = pair_test(rum[~rum["is_partial"]], m)[0]
        pk, mean_pr = kruskal_within(rum, m)
        rows.append({"metric": m, "events_used": ne, "AUC_True>False": auc, "events_AUC>0.5": nup,
                     "AUC_complete_only": auc_c, "p_pair": p, "p_kruskal": pk,
                     "pr_True": mean_pr.get("True", np.nan), "pr_False": mean_pr.get("False", np.nan),
                     "pr_Unverified": mean_pr.get("Unverified", np.nan)})
    out = pd.DataFrame(rows)
    out["q_BH_pair"] = bh(out["p_pair"])
    out["q_BH_kruskal"] = bh(out["p_kruskal"])
    print("\n=== Q1/Q2 : True vs False, DANS chaque événement (rumeurs seulement) ===")
    print(out[["metric", "events_used", "AUC_True>False", "events_AUC>0.5", "AUC_complete_only",
               "p_pair", "q_BH_pair"]].round(4).to_string(index=False))
    print("\n=== 3 classes, rang percentile dans l'événement (0.5 = médiane de l'événement) ===")
    print(out[["metric", "pr_True", "pr_False", "pr_Unverified", "p_kruskal", "q_BH_kruskal"]].round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(METRICS))
    for i, lab in enumerate(["True", "False", "Unverified"]):
        ax.bar(x + (i - 1) * .27, out[f"pr_{lab}"], .27, label=lab)
    ax.axhline(.5, color="k", lw=.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(METRICS, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("rang percentile moyen dans l'événement"); ax.legend(); ax.grid(axis="y", alpha=.3)
    ax.set_title("Cascades par véracité, contrôlé par événement", fontsize=10)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "09_q12_percentile_rank.png", dpi=150); plt.close(fig)
    return out


# ------------------------------------------------------------ Q3
def user_graph():
    e = pd.read_parquet(P / "edges.parquet", columns=["thread_id", "post_id", "parent_post_id", "user_id"])
    tw = pd.read_parquet(P / "tweets.parquet", columns=["thread_id", "post_id", "user_id", "label"])
    par = (tw[["thread_id", "post_id", "user_id"]]
           .rename(columns={"post_id": "parent_post_id", "user_id": "parent_user"}))
    e = e.dropna(subset=["parent_post_id", "user_id"]).merge(par, on=["thread_id", "parent_post_id"], how="inner")
    e = e[e["user_id"] != e["parent_user"]]
    w = e.groupby(["user_id", "parent_user"]).size().reset_index(name="weight")
    G = nx.from_pandas_edgelist(w, "user_id", "parent_user", "weight", create_using=nx.DiGraph)
    return G, tw


def influence():
    G, tw = user_graph()
    log.info("graphe utilisateurs : %d noeuds, %d arêtes", G.number_of_nodes(), G.number_of_edges())
    ind = dict(G.in_degree(weight="weight"))
    pr = nx.pagerank(G, weight="weight")
    bt = nx.betweenness_centrality(G, k=min(500, G.number_of_nodes()), seed=config.RANDOM_SEED)
    u = pd.DataFrame({"user_id": list(G.nodes)})
    u["in_degree_w"] = u["user_id"].map(ind)
    u["pagerank"] = u["user_id"].map(pr)
    u["betweenness"] = u["user_id"].map(bt)
    u["n_threads"] = u["user_id"].map(tw.groupby("user_id")["thread_id"].nunique()).fillna(0).astype(int)
    top = u.sort_values("pagerank", ascending=False).head(20).copy()
    lab = pd.crosstab(tw["user_id"], tw["label"]).reindex(top["user_id"]).fillna(0).astype(int)
    top = top.merge(lab, left_on="user_id", right_index=True, how="left")
    print("\n=== Q3 : 20 utilisateurs les plus influents (PageRank) ===")
    print(top.round(5).to_string(index=False))
    srt = np.sort(u["in_degree_w"].to_numpy())[::-1]
    k = max(1, int(.01 * len(srt)))
    print(f"\nCorrélations de Spearman entre mesures :\n{u[['in_degree_w', 'pagerank', 'betweenness']].corr('spearman').round(3).to_string()}")
    print(f"Le 1% d'utilisateurs les plus répondus reçoit {srt[:k].sum() / srt.sum():.1%} des réponses "
          f"({int((u['betweenness'] > 0).sum())} utilisateurs ont une intermédiarité > 0).")
    u.to_csv(REPORTS / "users_influence.csv", index=False, encoding="utf-8-sig")
    return u, top


# ------------------------------------------------------------ détecteur d'anomalies
def anomaly(df, windows=(5, 15, 60)):
    ev = df["event"].to_numpy()
    out = df[["thread_id", "event", "label", "is_rumour"]].copy()
    rows = []
    for W in windows:
        num, _ = M.window_columns(df, W)
        X = np.log1p(df[num].clip(lower=0)).to_numpy()
        susp = np.zeros(len(df))
        for e in sorted(set(ev)):
            te, tr = ev == e, ev != e                    # non supervisé : aucun label utilisé pour l'ajustement
            pipe = Pipeline([("sc", StandardScaler()),
                             ("if", IsolationForest(n_estimators=300, random_state=config.RANDOM_SEED, n_jobs=-1))])
            pipe.fit(X[tr])
            ref = np.sort(-pipe.score_samples(X[tr]))
            susp[te] = 100 * np.searchsorted(ref, -pipe.score_samples(X[te])) / len(ref)
        out[f"suspicion_w{W}"] = susp
        a1, a2 = [], []
        for e in sorted(set(ev)):
            g = out[out["event"] == e]
            if g["is_rumour"].nunique() == 2:
                a1.append(roc_auc_score(g["is_rumour"], g[f"suspicion_w{W}"]))
            f, t = g[g["label"] == "False"], g[g["label"] == "True"]
            if len(f) >= MIN_N and len(t) >= MIN_N:
                a2.append(roc_auc_score(np.r_[np.ones(len(f)), np.zeros(len(t))], np.r_[f[f"suspicion_w{W}"], t[f"suspicion_w{W}"]]))
        top10 = out[f"suspicion_w{W}"] >= 90
        rows.append({"window_min": W, "AUC_rumour_vs_non_mean": np.mean(a1), "events_A": len(a1),
                     "AUC_False_vs_True_mean": np.mean(a2) if a2 else np.nan, "events_B": len(a2),
                     "rumour_share_in_top10pct": float(out.loc[top10, "is_rumour"].mean()),
                     "rumour_share_overall": float(out["is_rumour"].mean())})
    res = pd.DataFrame(rows)
    print("\n=== DÉTECTEUR D'ANOMALIES (Isolation Forest, LOEO, non supervisé) ===")
    print(res.round(3).to_string(index=False))
    print("(AUC 0.5 = le score ne sépare rien.)", config.DISCLAIMER)
    out.to_parquet(P / "anomaly_scores.parquet", index=False)
    return res


# ------------------------------------------------------------ explication + erreurs (tâche A)
def explain(df):
    cols = [c for c in df.columns if c.startswith("src_")]
    y = df["is_rumour"].astype(int).to_numpy()
    pipe = M.make_pipe("logreg_num_tfidf", cols, "source_text").fit(df[cols + ["source_text"]], y)
    pre = pipe.named_steps["pre"]
    names = np.array(cols + list(pre.named_transformers_["txt"].get_feature_names_out()))
    coef = pipe.named_steps["clf"].coef_[0]
    assert len(names) == len(coef), "noms et coefficients désalignés"
    o = np.argsort(coef)
    print("\n=== TÂCHE A : coefficients (modèle ajusté sur tout, pour expliquer, pas pour évaluer) ===")
    print("Vers RUMEUR :", ", ".join(f"{n} ({c:+.2f})" for n, c in zip(names[o[::-1][:15]], coef[o[::-1][:15]])))
    print("Vers NON-RUMEUR :", ", ".join(f"{n} ({c:+.2f})" for n, c in zip(names[o[:15]], coef[o[:15]])))
    try:
        import shap
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=config.RANDOM_SEED).fit(df[cols], y)
        sv = shap.TreeExplainer(rf)(df[cols])
        vals = sv.values[:, :, 1] if sv.values.ndim == 3 else sv.values
        shap.summary_plot(vals, df[cols], show=False)
        plt.tight_layout(); plt.savefig(config.FIG_DIR / "09_shap_taskA_source.png", dpi=150, bbox_inches="tight"); plt.close()
        print("SHAP : figure 09_shap_taskA_source.png")
    except Exception as e:
        log.warning("SHAP sauté (%s)", e)


def errors(df):
    cols = [c for c in df.columns if c.startswith("src_")]
    y, p, pred, _ = T.binary_loeo(df, cols, "source_text")
    d = df[["thread_id", "event", "label", "source_text"]].assign(p=p, pred=pred, y=y)
    print("\n=== ERREURS TÂCHE A (source seule) : rappel des rumeurs par label ===")
    print(d[d["y"] == 1].groupby("label")["pred"].mean().round(3).to_string())
    print("\nRappel des rumeurs par événement :")
    print(d[d["y"] == 1].groupby("event")["pred"].agg(["mean", "size"]).round(3).to_string())
    pd.set_option("display.max_colwidth", 110)
    print("\nRumeurs les plus 'non-rumeur' selon le modèle :")
    print(d[d["y"] == 1].nsmallest(10, "p")[["event", "label", "p", "source_text"]].round(3).to_string(index=False))
    print("\nNon-rumeurs les plus 'rumeur' :")
    print(d[d["y"] == 0].nlargest(10, "p")[["event", "p", "source_text"]].round(3).to_string(index=False))
    d.drop(columns="source_text").to_csv(REPORTS / "errors_taskA.csv", index=False, encoding="utf-8-sig")


def run():
    df = load()
    q = q12(df)
    q.to_csv(REPORTS / "results_q1_q2.csv", index=False, encoding="utf-8-sig")
    influence()
    anomaly(df).to_csv(REPORTS / "results_anomaly.csv", index=False, encoding="utf-8-sig")
    explain(df)
    errors(df)