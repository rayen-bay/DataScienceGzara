"""Higgs Twitter (juillet 2012) : analyse de diffusion. PIPELINE SÉPARÉ de PHEME (pas de labels, ids différents).
Le fichier activity n'a pas d'id de tweet : on étudie la diffusion PAR AUTEUR (tous les retweets reçus par un
utilisateur forment un flux), pas des cascades par tweet.
Sens supposé : src = utilisateur qui agit (RT/MT/RE), dst = utilisateur visé (vérifié par un contrôle)."""
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score

import config
from src import higgs_loader as hg
from src.utils import get_logger

log = get_logger("higgs_analysis")
REPORTS = config.FIG_DIR.parent
OUT_DIR = config.DATA_PROCESSED / "higgs"
KINDS = ["RT", "MT", "RE"]
K_BETWEENNESS = 200          # sources échantillonnées pour l'intermédiarité (approximation)
MIN_SIZE = 20                # diffusion "assez grosse" pour l'étude de la popularité précoce
PHEME_TOP1_SHARE = 0.43      # phase 9 : part des réponses reçues par le 1% d'utilisateurs les plus répondus


def check(cond, msg, hard=True):
    if cond:
        log.info("OK : %s", msg)
    elif hard:
        raise AssertionError(f"Validation échouée : {msg}")
    else:
        log.warning("À SURVEILLER : %s", msg)


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def top_share(x, frac):
    x = np.sort(np.asarray(x, float))[::-1]
    return float(x[:max(1, int(frac * len(x)))].sum() / x.sum())


def hill_alpha(x, xmin):
    """Exposant de loi de puissance (estimateur discret approché, Clauset et al.). Indicatif seulement."""
    t = np.asarray(x, float)
    t = t[t >= xmin]
    return float(1 + len(t) / np.sum(np.log(t / (xmin - 0.5)))), len(t)


# ------------------------------------------------------------ chargement
def load():
    a = hg.load_activity()
    n0 = len(a)
    a = a[a["src"] != a["dst"]].sort_values("ts").reset_index(drop=True)
    a["t_h"] = (a["ts"] - a["ts"].iloc[0]) / 3600.0
    log.info("auto-interactions retirées : %d (sur %d)", n0 - len(a), n0)
    check(a["t_h"].max() / 24 <= 10, f"durée de l'activité : {a['t_h'].max() / 24:.1f} jours", hard=False)
    return a


def overview(a):
    cnt = a["interaction"].value_counts()
    users = pd.concat([a["src"], a["dst"]]).nunique()
    print("\n=== APERÇU HIGGS (activity) ===")
    print("période :", pd.to_datetime(a["ts"].iloc[0], unit="s", utc=True), "->",
          pd.to_datetime(a["ts"].iloc[-1], unit="s", utc=True))
    print(cnt.to_string())
    print("interactions :", len(a), "| utilisateurs distincts :", users)
    return {"n_interactions": len(a), "n_users": users, **{f"n_{k}": int(cnt.get(k, 0)) for k in KINDS}}


# ------------------------------------------------------------ série temporelle
def timeline(a):
    hour = a["t_h"].astype(int).rename("hour")
    ts = a.groupby([hour, a["interaction"]]).size().unstack(fill_value=0)
    ts = ts.reindex(range(int(hour.max()) + 1), fill_value=0)
    for k in KINDS:
        if k not in ts:
            ts[k] = 0
    total = ts[KINDS].sum(axis=1)
    peak = int(total.idxmax())
    hits = total.loc[peak:][total.loc[peak:] <= total.loc[peak] / 2]
    half = float(hits.index[0] - peak) if len(hits) else np.nan
    share24 = float(total.loc[peak:peak + 23].sum() / total.sum())
    peak_dt = pd.to_datetime(a["ts"].iloc[0], unit="s", utc=True) + pd.Timedelta(hours=peak)
    print(f"\n=== TIMELINE : pic à {peak_dt} UTC ({int(total.loc[peak])} interactions/h), "
          f"demi-vie après le pic : {half} h, {share24:.1%} de l'activité dans les 24 h qui suivent le pic ===")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, log_y in zip(axes, [False, True]):
        ax.stackplot(ts.index / 24, [ts[k] for k in KINDS], labels=KINDS)
        ax.set_xlabel("jours depuis la première interaction")
        ax.set_ylabel("interactions par heure")
        if log_y:
            ax.set_yscale("log")
        ax.grid(alpha=.3)
    axes[0].legend()
    axes[0].set_title("Activité Higgs par type", fontsize=10)
    axes[1].set_title("Même série, échelle log", fontsize=10)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "11_higgs_timeline.png", dpi=150)
    plt.close(fig)
    return {"peak_hour": peak, "peak_interactions_per_h": int(total.loc[peak]),
            "half_life_h": half, "share_24h_after_peak": share24}


# ------------------------------------------------------------ diffusion par auteur
def diffusion(a):
    rt = a[a["interaction"] == "RT"].sort_values(["dst", "ts"]).copy()
    d = rt.groupby("dst").agg(size=("src", "size"), n_retweeters=("src", "nunique"),
                              t_first=("t_h", "min"), t_last=("t_h", "max"))
    d["duration_h"] = d["t_last"] - d["t_first"]
    rt["rank"] = rt.groupby("dst").cumcount() + 1
    rt["n"] = rt["dst"].map(d["size"])
    half_t = rt[rt["rank"] >= np.ceil(rt["n"] / 2)].groupby("dst")["t_h"].first()
    d["half_time_h"] = half_t - d["t_first"]
    check(int(d["size"].sum()) == len(rt), "somme des tailles = nombre de retweets")
    check(bool((d["n_retweeters"] <= d["size"]).all()), "retweeteurs distincts <= taille")
    check(bool((d["half_time_h"] <= d["duration_h"] + 1e-9).all()), "temps de demi-taille <= durée")
    return d, rt


def tail_stats(d):
    s = d["size"].to_numpy()
    out = {"rt_authors": len(d), "rt_median_size": float(np.median(s)), "rt_share_size1": float((s == 1).mean()),
           "rt_gini": gini(s), "rt_top1pct_share": top_share(s, .01), "rt_top10pct_share": top_share(s, .10)}
    print("\n=== DIFFUSION PAR AUTEUR (retweets reçus) ===")
    print(f"{out['rt_authors']} auteurs retweetés | taille médiane {out['rt_median_size']:.0f} | "
          f"{out['rt_share_size1']:.1%} reçoivent 1 seul retweet")
    print(f"Gini {out['rt_gini']:.3f} | le 1% le plus retweeté capte {out['rt_top1pct_share']:.1%} des retweets, "
          f"les 10% : {out['rt_top10pct_share']:.1%}")
    for xm in (5, 10, 20):
        al, n = hill_alpha(s, xm)
        out[f"alpha_xmin{xm}"] = al
        print(f"exposant approché (xmin={xm}, {n} auteurs) : {al:.2f}")
    x = np.sort(s)
    y = 1 - np.arange(len(x)) / len(x)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.loglog(x, y, ".", ms=3)
    ax.set_xlabel("retweets reçus par auteur")
    ax.set_ylabel("P(taille >= x)")
    ax.set_title("Higgs : queue lourde de la diffusion", fontsize=10)
    ax.grid(alpha=.3, which="both")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "11_higgs_size_ccdf.png", dpi=150)
    plt.close(fig)
    return out


def early_popularity(rt, d):
    """Les retweets des W premières minutes (après le premier) prédisent-ils les suivants ?"""
    rt = rt.copy()
    rt["rel_h"] = rt["t_h"] - rt["dst"].map(d["t_first"])
    big = d.index[d["size"] >= MIN_SIZE]
    rows, early60 = [], None
    for W in config.TIME_WINDOWS_MIN:
        early = rt[rt["rel_h"] <= W / 60].groupby("dst").size().reindex(big).fillna(0)
        later = d.loc[big, "size"] - early
        if W == 60:
            early60 = (early, later)
        if early.nunique() < 2 or later.nunique() < 2:
            rows.append({"window_min": W, "n_authors": len(big), "spearman_early_vs_later": np.nan, "auc_top10pct_later": np.nan})
            continue
        top = (later >= later.quantile(.9)).astype(int)
        rows.append({"window_min": W, "n_authors": len(big),
                     "spearman_early_vs_later": float(stats.spearmanr(early, later).statistic),
                     "auc_top10pct_later": float(roc_auc_score(top, early))})
    res = pd.DataFrame(rows)
    print(f"\n=== POPULARITÉ PRÉCOCE (auteurs avec >= {MIN_SIZE} retweets ; 'later' = taille finale - retweets précoces) ===")
    print(res.round(3).to_string(index=False))
    if early60 is not None:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        hb = ax.hexbin(early60[0] + 1, early60[1] + 1, xscale="log", yscale="log", bins="log", gridsize=35, cmap="Blues")
        fig.colorbar(hb, label="nb d'auteurs (log)")
        ax.set_xlabel("retweets dans la 1re heure + 1")
        ax.set_ylabel("retweets suivants + 1")
        ax.set_title("Higgs : début de diffusion vs suite", fontsize=10)
        fig.tight_layout()
        fig.savefig(config.FIG_DIR / "11_higgs_early_vs_later.png", dpi=150)
        plt.close(fig)
    return res


def early_popularity_controlled(rt, d, bin_h=6, min_bin=30, min_early60=5):
    """Cohorte choisie sur l'info de la 1re heure (>= 5 retweets), pas sur la taille finale.
    Spearman DANS des tranches de 6 h de date de début ; auteurs avec >= 24 h de suivi."""
    rt = rt.copy()
    rt["rel_h"] = rt["t_h"] - rt["dst"].map(d["t_first"])
    t_end = rt["t_h"].max()
    e60 = rt[rt["rel_h"] <= 1].groupby("dst").size()
    cohort = e60.index[(e60 >= min_early60) & (d.loc[e60.index, "t_first"] <= t_end - 24)]
    grp = (d.loc[cohort, "t_first"] // bin_h).astype(int)
    rows = []
    for W in config.TIME_WINDOWS_MIN:
        early = rt[rt["rel_h"] <= W / 60].groupby("dst").size().reindex(cohort).fillna(0)
        later = d.loc[cohort, "size"] - early
        rs, ns = [], []
        for _, idx in grp.groupby(grp).groups.items():
            if len(idx) < min_bin or early[idx].nunique() < 2 or later[idx].nunique() < 2:
                continue
            rs.append(stats.spearmanr(early[idx], later[idx]).statistic)
            ns.append(len(idx))
        rows.append({"window_min": W, "n_authors": len(cohort), "n_bins": len(rs),
                     "spearman_within_start_bin": float(np.average(rs, weights=ns)) if rs else np.nan})
    res = pd.DataFrame(rows)
    print("\n=== POPULARITÉ PRÉCOCE, cohorte sélectionnée à 1 h, contrôlée par la date de début ===")
    print(res.round(3).to_string(index=False))
    return res

# ------------------------------------------------------------ graphes d'utilisateurs
def graph_metrics(a, kind):
    s = a[a["interaction"] == kind].groupby(["src", "dst"]).size().reset_index(name="weight")
    G = nx.from_pandas_edgelist(s, "src", "dst", "weight", create_using=nx.DiGraph)
    u = pd.DataFrame({"user_id": list(G.nodes)})
    u["in_degree_w"] = u["user_id"].map(dict(G.in_degree(weight="weight")))
    u["out_degree_w"] = u["user_id"].map(dict(G.out_degree(weight="weight")))
    u["pagerank"] = u["user_id"].map(nx.pagerank(G, weight="weight"))
    k = min(K_BETWEENNESS, G.number_of_nodes())
    u["betweenness"] = u["user_id"].map(nx.betweenness_centrality(G, k=k, seed=config.RANDOM_SEED))
    return G, u


def graphs(a):
    out, tops = {}, {}
    for kind in KINDS:
        log.info("graphe %s ...", kind)
        G, u = graph_metrics(a, kind)
        sh_in, sh_out = top_share(u["in_degree_w"], .01), top_share(u["out_degree_w"], .01)
        if kind == "RT":
            check(sh_in > sh_out, "RT : les arêtes arrivent vers peu d'auteurs (sens src=retweeteur, dst=auteur)", hard=False)
        top = lambda c: set(u.nlargest(100, c)["user_id"])
        jac = lambda x, y: len(x & y) / len(x | y)
        print(f"\n=== GRAPHE {kind} : {G.number_of_nodes()} noeuds, {G.number_of_edges()} arêtes ===")
        print(f"1% les plus ciblés : {sh_in:.1%} des interactions reçues | 1% les plus actifs : {sh_out:.1%} des émises")
        print("Spearman entre mesures :\n", u[["in_degree_w", "pagerank", "betweenness"]].corr("spearman").round(3).to_string())
        print(f"recouvrement des top 100 (Jaccard) : PageRank/degré {jac(top('pagerank'), top('in_degree_w')):.2f}, "
              f"PageRank/intermédiarité {jac(top('pagerank'), top('betweenness')):.2f}")
        print(f"{int((u['betweenness'] > 0).sum())} utilisateurs ont une intermédiarité > 0 (approx., {K_BETWEENNESS} sources)")
        out[f"{kind}_top1pct_in_share"] = sh_in
        out[f"{kind}_nodes"], out[f"{kind}_edges"] = G.number_of_nodes(), G.number_of_edges()
        tops[kind] = u.sort_values("pagerank", ascending=False).head(1000)
        tops[kind].to_csv(REPORTS / f"higgs_top_users_{kind}.csv", index=False, encoding="utf-8-sig")
        if kind == "RT":
            print("\nTop 20 (PageRank) :\n", tops[kind].head(20).round(5).to_string(index=False))
    print(f"\nRéférence PHEME (graphe de réponses, phase 9) : 1% des utilisateurs reçoit {PHEME_TOP1_SHARE:.0%} des réponses "
          f"| Higgs RE : {out['RE_top1pct_in_share']:.1%}")
    return out


def run():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    a = load()
    summ = {}
    summ.update(overview(a))
    summ.update(timeline(a))
    d, rt = diffusion(a)
    summ.update(tail_stats(d))
    ep = early_popularity(rt, d)
    early_popularity_controlled(rt, d).to_csv(REPORTS / "results_higgs_early_controlled.csv", index=False, encoding="utf-8-sig")
    summ.update(graphs(a))
    d.to_parquet(OUT_DIR / "diffusion_by_author.parquet")
    ep.to_csv(REPORTS / "results_higgs_early.csv", index=False, encoding="utf-8-sig")
    pd.Series(summ, name="value").to_csv(REPORTS / "results_higgs.csv", header=True, encoding="utf-8-sig")
    print("\nSignal descriptif seulement : Higgs n'a pas de labels de véracité.")
    return summ