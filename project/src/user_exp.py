"""B1 : les métadonnées d'utilisateur améliorent-elles les tâches A et B ? Même protocole que la phase 8."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm

import config
from src import final
from src import models as M
from src import tasks as T

REPORTS = config.FIG_DIR.parent
MODELS_USED = ["logreg_num_tfidf", "hgb_num"]


def feature_sets(df):
    base = [c for c in df.columns if c.startswith("src_")]
    au = [c for c in df.columns if c.startswith("au_")]
    sets = {"source": (base, "source_text", MODELS_USED),
            "author_meta_only": (au, "source_text", ["hgb_num"]),      # numérique seulement (le texte est ignoré par hgb_num)
            "source+author": (base + au, "source_text", MODELS_USED)}
    for W in (5, 60):
        num, txt = M.window_columns(df, W)
        ru = [c for c in df.columns if c.startswith("ru_") and c.endswith(f"_w{W}")]
        sets[f"source+author+replies_{W}min"] = (list(dict.fromkeys(num + au + ru)), txt, MODELS_USED)
    return sets


def run():
    df = M.load_data()
    fu = pd.read_parquet(config.DATA_PROCESSED / "features_user.parquet")
    df = df.merge(fu, on="thread_id", how="left", validate="1:1")
    M.check(not df[[c for c in fu.columns if c != "thread_id"]].isna().any().any(), "features utilisateur sans valeur manquante")
    sets = feature_sets(df)
    ev = df["event"].to_numpy()
    y4 = df["y"].to_numpy()
    base_ver, base_sd = final.random_baseline_mean(df)
    jobs = [(n, m) for n, (_, _, ms) in sets.items() for m in ms]
    rows, auc_ev = [], {}
    try:
        for name, m in tqdm(jobs, desc="jeux de features x modèle"):
            num, txt, _ = sets[name]
            T.MODEL = m
            y, p, pred, _ = T.binary_loeo(df, num, txt)
            yv, pv, rum = T.veracity_loeo(df, num, txt)
            aucs = {e: roc_auc_score(y[ev == e], p[ev == e]) for e in sorted(set(ev)) if len(set(y[ev == e])) == 2}
            auc_ev[(name, m)] = aucs
            rows.append({"model": m, "features": name, "n_features": len(num), **T.binary_metrics(y, p, pred),
                         "auc_event_mean": float(np.mean(list(aucs.values()))), **T.veracity_metrics(yv, pv, rum),
                         "macro_f1_4class_hier": f1_score(y4, np.where(pred == 1, pv, 3), labels=[0, 1, 2, 3],
                                                          average="macro", zero_division=0)})
    finally:
        T.MODEL = "logreg_num_tfidf"
    res = pd.DataFrame(rows)
    print("\n=== B1 : TÂCHE A (rumeur vs non-rumeur) ===")
    print(res[["model", "features", "n_features", "auc_event_mean", "auc_pooled", "macro_f1_tuned",
               "rumour_precision", "rumour_recall"]].round(3).to_string(index=False))
    print(f"\n=== B1 : TÂCHE B (véracité sur les rumeurs ; baseline aléatoire {base_ver:.3f} +/- {base_sd:.3f}) ===")
    print(res[["model", "features", "ver_macro_f1", "ver_f1_True", "ver_f1_False", "ver_f1_Unverified",
               "macro_f1_4class_hier"]].round(3).to_string(index=False))
    print("\n=== AUC PAR ÉVÉNEMENT : jeu de features vs 'source' (même modèle) ===")
    for (name, m), a in auc_ev.items():
        if name in ("source", "author_meta_only") or (("source", m) not in auc_ev):
            continue
        ref = auc_ev[("source", m)]
        d = [a[e] - ref[e] for e in a if e in ref]
        print(f"{m:18s} {name:30s}: mieux dans {sum(x > 0 for x in d)}/{len(d)} événements, écart moyen {np.mean(d):+.3f}")
    res.to_csv(REPORTS / "results_user_features.csv", index=False, encoding="utf-8-sig")
    return res