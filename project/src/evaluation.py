"""C : split aléatoire vs leave-one-event-out, et intervalles de confiance (bootstrap sur les threads)."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

import config
from src import final
from src import models as M
from src import tasks as T

REPORTS = config.FIG_DIR.parent
N_BOOT = 1000


def random_cv_taskA(df, num, txt, k=5):
    y = df["is_rumour"].astype(int).to_numpy()
    X = df[num + [txt]]
    p = np.zeros(len(df))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=config.RANDOM_SEED).split(X, y):
        p[te] = T._proba(num, txt, X, y, tr, te, 2)[:, 1]
    return y, p


def random_cv_taskB(df, num, txt, k=5):
    r = df[df["is_rumour"]].reset_index(drop=True)
    yv = r["label"].map(T.VER2ID).to_numpy()
    X = r[num + [txt]]
    pred = np.zeros(len(r), dtype=int)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=config.RANDOM_SEED).split(X, yv):
        pred[te] = T._proba(num, txt, X, yv, tr, te, 3).argmax(1)
    return yv, pred


def ci(fn, n, rng):
    vals = [fn(rng.integers(0, n, n)) for _ in range(N_BOOT)]
    return tuple(np.percentile(vals, [2.5, 97.5]))


def macro3(y, p):
    return f1_score(y, p, labels=[0, 1, 2], average="macro", zero_division=0)


def run():
    df = M.load_data()
    num = [c for c in df.columns if c.startswith("src_")]
    txt = "source_text"
    rng = np.random.default_rng(config.RANDOM_SEED)
    ev = df["event"].to_numpy()

    # tâche A
    y, p_loeo, pred, _ = T.binary_loeo(df, num, txt)
    _, p_rand = random_cv_taskA(df, num, txt)
    auc_l, auc_r = roc_auc_score(y, p_loeo), roc_auc_score(y, p_rand)
    lo, hi = ci(lambda i: roc_auc_score(y[i], p_loeo[i]), len(y), rng)
    f1_l = f1_score(y, pred, average="macro")
    flo, fhi = ci(lambda i: f1_score(y[i], pred[i], average="macro"), len(y), rng)
    per_ev = [roc_auc_score(y[ev == e], p_loeo[ev == e]) for e in sorted(set(ev)) if len(set(y[ev == e])) == 2]

    # tâche B (rumeurs seulement)
    yv, pv, rum = T.veracity_loeo(df, num, txt)
    yb, pb = yv[rum], pv[rum]
    yr, pr = random_cv_taskB(df, num, txt)
    b_l, b_r = macro3(yb, pb), macro3(yr, pr)
    blo, bhi = ci(lambda i: macro3(yb[i], pb[i]), len(yb), rng)
    base, base_sd = final.random_baseline_mean(df)

    res = pd.DataFrame([
        {"tâche": "A : AUC rumeur vs non-rumeur", "split aléatoire": auc_r, "leave-one-event-out": auc_l,
         "IC95% LOEO": f"[{lo:.3f}, {hi:.3f}]", "référence": "0.5 = hasard"},
        {"tâche": "A : macro-F1 (seuil nested)", "split aléatoire": np.nan, "leave-one-event-out": f1_l,
         "IC95% LOEO": f"[{flo:.3f}, {fhi:.3f}]", "référence": "-"},
        {"tâche": "B : macro-F1 véracité", "split aléatoire": b_r, "leave-one-event-out": b_l,
         "IC95% LOEO": f"[{blo:.3f}, {bhi:.3f}]", "référence": f"hasard (priors) {base:.3f} +/- {base_sd:.3f}"}])
    print("\n=== SPLIT ALÉATOIRE vs LEAVE-ONE-EVENT-OUT (source seule, régression logistique + TF-IDF) ===")
    print(res.round(3).to_string(index=False))
    print(f"\nAUC de la tâche A par événement : min {min(per_ev):.3f}, médiane {np.median(per_ev):.3f}, max {max(per_ev):.3f} "
          f"({len(per_ev)} événements)")
    print("Le bootstrap rééchantillonne des threads, qui sont corrélés dans un événement : les IC sont trop étroits, "
          "la dispersion entre événements est plus honnête.")
    res.to_csv(REPORTS / "results_evaluation.csv", index=False, encoding="utf-8-sig")
    return res