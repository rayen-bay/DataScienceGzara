"""Phase 8 : deux sous-tâches, source seule vs source+réponses, seuil réglé DANS les folds (nested LOEO)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold
from tqdm import tqdm

import config
from src import models as M
from src.utils import get_logger

log = get_logger("tasks")
REPORTS = config.FIG_DIR.parent
MODEL = "logreg_num_tfidf"
VER = ["True", "False", "Unverified"]          # mêmes ids que config.LABELS (0, 1, 2) ; Non-rumour = 3
VER2ID = {l: i for i, l in enumerate(VER)}
GRID = np.linspace(0.05, 0.95, 91)


def feature_sets(df):
    src_cols = [c for c in df.columns if c.startswith("src_")]
    sets = {"source_only": (src_cols, "source_text")}
    for W in config.TIME_WINDOWS_MIN:
        num, txt = M.window_columns(df, W)
        sets[f"source+replies_{W}min"] = (num, txt)
    return sets


def _proba(num, txt, X, y, tr, te, n_cls):
    pipe = M.make_pipe(MODEL, num, txt)
    pipe.fit(X.iloc[tr], y[tr])
    out = np.zeros((len(te), n_cls))
    out[:, pipe.classes_.astype(int)] = pipe.predict_proba(X.iloc[te])
    return out


def best_threshold(p, y):
    sc = [f1_score(y, (p >= t).astype(int), average="macro", zero_division=0) for t in GRID]
    return float(GRID[int(np.argmax(sc))])


# ------------------------------------------------------------ tâche A : rumeur vs non-rumeur
def binary_loeo(df, num, txt):
    y = df["is_rumour"].astype(int).to_numpy()
    ev = df["event"].to_numpy()
    X = df[num + [txt]]
    p = np.zeros(len(df))
    pred = np.zeros(len(df), dtype=int)
    thr = {}
    for e in sorted(set(ev)):
        te = np.where(ev == e)[0]
        tr = np.where(ev != e)[0]
        p[te] = _proba(num, txt, X, y, tr, te, 2)[:, 1]
        inner = np.zeros(len(tr))                       # seuil choisi sans toucher à l'événement testé
        for a, b in GroupKFold(n_splits=4).split(tr, groups=ev[tr]):
            inner[b] = _proba(num, txt, X, y, tr[a], tr[b], 2)[:, 1]
        thr[e] = best_threshold(inner, y[tr])
        pred[te] = (p[te] >= thr[e]).astype(int)
    return y, p, pred, thr


def binary_metrics(y, p, pred):
    return {"auc_pooled": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "macro_f1_thr0.5": f1_score(y, (p >= .5).astype(int), average="macro"),
            "macro_f1_tuned": f1_score(y, pred, average="macro"),
            "rumour_precision": precision_score(y, pred, zero_division=0),
            "rumour_recall": recall_score(y, pred, zero_division=0)}


# ------------------------------------------------------------ tâche B : véracité (rumeurs seulement)
def veracity_loeo(df, num, txt):
    rum = df["is_rumour"].to_numpy().astype(bool)
    yv = df["label"].map(VER2ID).fillna(-1).astype(int).to_numpy()
    M.check(bool((yv[rum] >= 0).all()), "toutes les rumeurs ont un label de véracité")
    ev = df["event"].to_numpy()
    X = df[num + [txt]]
    pred = np.full(len(df), -1)
    for e in sorted(set(ev)):
        te = np.where(ev == e)[0]
        tr = np.where((ev != e) & rum)[0]               # entraînement : rumeurs des autres événements
        pred[te] = _proba(num, txt, X, yv, tr, te, 3).argmax(1)   # prédit aussi les non-rumeurs (pour la hiérarchie)
    return yv, pred, rum


def veracity_metrics(yv, pv, rum):
    f = f1_score(yv[rum], pv[rum], labels=[0, 1, 2], average=None, zero_division=0)
    return {"ver_macro_f1": float(f.mean()), **{f"ver_f1_{VER[i]}": float(f[i]) for i in range(3)}}


def random_veracity_baseline(yv, rum, seed=config.RANDOM_SEED):
    rng = np.random.default_rng(seed)
    y = yv[rum]
    pr = np.bincount(y, minlength=3) / len(y)
    return float(f1_score(y, rng.choice(3, size=len(y), p=pr), labels=[0, 1, 2], average="macro"))


# ------------------------------------------------------------ run
def run(save=True):
    df = M.load_data()
    sets = feature_sets(df)
    ev = df["event"].to_numpy()
    y4 = df["y"].to_numpy()
    rows, per_ev, store = [], [], {}

    for name, (num, txt) in tqdm(sets.items(), desc="jeux de features"):
        y, p, pred, thr = binary_loeo(df, num, txt)
        yv, pv, rum = veracity_loeo(df, num, txt)
        final = np.where(pred == 1, pv, 3)               # hiérarchie : non-rumeur sinon véracité
        aucs = []
        for e in sorted(set(ev)):
            m = ev == e
            auc = roc_auc_score(y[m], p[m]) if len(set(y[m])) == 2 else np.nan
            aucs.append(auc)
            per_ev.append({"features": name, "event": e, "n_threads": int(m.sum()), "auc": auc,
                           "macro_f1_present": M.macro_present(y[m], pred[m]), "threshold": thr[e]})
        rows.append({"features": name, "n_num": len(num), **binary_metrics(y, p, pred),
                     "auc_event_mean": float(np.nanmean(aucs)), "thr_mean": float(np.mean(list(thr.values()))),
                     **veracity_metrics(yv, pv, rum),
                     "macro_f1_4class_hier": f1_score(y4, final, labels=[0, 1, 2, 3], average="macro", zero_division=0)})
        store[name] = final

    res = pd.DataFrame(rows)
    pe = pd.DataFrame(per_ev)
    base = random_veracity_baseline(yv, rum)

    # contrôles
    M.check(res["auc_pooled"].between(0, 1).all(), "AUC entre 0 et 1")
    M.check(bool((res["thr_mean"].between(0.05, 0.95)).all()), "seuils moyens dans la grille")

    print("\n=== TÂCHE A : rumeur vs non-rumeur (LOEO, seuil nested) ===")
    print(res[["features", "auc_pooled", "auc_event_mean", "pr_auc", "macro_f1_thr0.5", "macro_f1_tuned",
               "rumour_precision", "rumour_recall", "thr_mean"]].round(3).to_string(index=False))
    print(f"\n=== TÂCHE B : véracité sur les rumeurs (baseline aléatoire selon les priors : {base:.3f}) ===")
    print(res[["features", "ver_macro_f1", "ver_f1_True", "ver_f1_False", "ver_f1_Unverified"]].round(3).to_string(index=False))
    print("\n=== 4 CLASSES RECONSTRUITES (hiérarchie) vs 0.33 du modèle plat ===")
    print(res[["features", "macro_f1_4class_hier"]].round(3).to_string(index=False))

    src = pe[pe["features"] == "source_only"].set_index("event")
    print("\n=== SOURCE SEULE vs SOURCE+RÉPONSES : macro-F1 tuned par événement (nb d'événements où +réponses > source) ===")
    for name in sets:
        if name == "source_only":
            continue
        cur = pe[pe["features"] == name].set_index("event")
        print(f"{name}: {int((cur['macro_f1_present'] > src['macro_f1_present']).sum())}/{len(cur)} événements, "
              f"écart moyen {float((cur['macro_f1_present'] - src['macro_f1_present']).mean()):+.3f}")

    if save:
        res.to_csv(REPORTS / "results_phase8.csv", index=False, encoding="utf-8-sig")
        pe.to_csv(REPORTS / "results_phase8_per_event.csv", index=False, encoding="utf-8-sig")
        plot_results(res, df, store)
    return res, pe


def plot_results(res, df, store):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True)
    for ax, col, title in zip(axes, ["auc_event_mean", "ver_macro_f1", "macro_f1_4class_hier"],
                              ["A : AUC moyen par événement", "B : macro-F1 véracité", "4 classes (hiérarchie)"]):
        ax.bar(range(len(res)), res[col])
        ax.set_xticks(range(len(res)))
        ax.set_xticklabels(res["features"], rotation=40, ha="right", fontsize=7)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "08_source_vs_replies.png", dpi=150)
    plt.close(fig)

    best = res.sort_values("macro_f1_4class_hier", ascending=False).iloc[0]["features"]
    cm = confusion_matrix(df["y"], store[best], labels=[0, 1, 2, 3], normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_xticklabels(config.LABELS, rotation=30, ha="right")
    ax.set_yticks(range(4)); ax.set_yticklabels(config.LABELS)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black")
    ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
    ax.set_title(f"Hiérarchie, {best}", fontsize=10)
    fig.colorbar(im, label="normalisé par ligne")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "08_confusion_hierarchy.png", dpi=150)
    plt.close(fig)