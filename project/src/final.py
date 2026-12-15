"""Phase 10 : modèle final (tâche A, source seule), scores par thread pour l'app, tableau de synthèse."""
import re

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import config
from src import features as F
from src import models as M
from src import tasks as T
from src.prepare import normalise_text
from src.utils import get_logger

log = get_logger("final")
MODEL_PATH = config.MODELS_DIR / "taskA_source.joblib"
SCORES_PATH = config.DATA_PROCESSED / "thread_scores.parquet"
REPORTS = config.FIG_DIR.parent


def src_row(text: str, lang_en: bool = True) -> dict:
    """Mêmes features source que la phase 6, calculées depuis un texte brut."""
    t = text or ""
    return {"src_n_chars": len(t), "src_has_q": int("?" in t), "src_has_excl": int("!" in t),
            "src_has_url": int(bool(re.search(F.URL, t))), "src_n_mentions": len(re.findall(r"@\w+", t)),
            "src_n_hashtags": len(re.findall(r"#\w+", t)), "src_is_deny": int(bool(re.search(F.DENY, t))),
            "src_is_support": int(bool(re.search(F.SUPPORT, t))),
            "src_is_rt": int(bool(re.match(r"(?i)^RT\s+@", t))), "src_lang_en": int(lang_en)}


def score_text(bundle: dict, text: str, lang_en: bool = True) -> float:
    row = {**src_row(text, lang_en), "source_text": normalise_text(text)}
    X = pd.DataFrame([row])[bundle["cols"] + ["source_text"]]
    return float(bundle["pipe"].predict_proba(X)[0, 1])


def train_final():
    df = M.load_data()
    cols = [c for c in df.columns if c.startswith("src_")]
    X = df[cols + ["source_text"]]
    y = df["is_rumour"].astype(int).to_numpy()
    ev = df["event"].to_numpy()

    # scores hors-échantillon : 9 folds groupés par événement = leave-one-event-out
    oof = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=df["event"].nunique()).split(X, y, groups=ev):
        oof[te] = T._proba(cols, "source_text", X, y, tr, te, 2)[:, 1]
    thr = T.best_threshold(oof, y)
    auc = roc_auc_score(y, oof)
    M.check(0.5 < auc < 1, f"AUC hors-événement = {auc:.3f}")
    log.info("seuil de signalement (choisi sur scores hors-événement) : %.2f", thr)

    pipe = M.make_pipe("logreg_num_tfidf", cols, "source_text").fit(X, y)   # modèle final : tout le jeu
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipe": pipe, "cols": cols, "threshold": thr, "auc_oof": auc}, MODEL_PATH)

    sc = df[["thread_id", "event", "label", "is_rumour", "source_text"]].assign(p_rumour_oof=oof)
    an = pd.read_parquet(config.DATA_PROCESSED / "anomaly_scores.parquet")[["thread_id", "suspicion_w15"]]
    sc = sc.merge(an, on="thread_id", how="left")
    sc["flagged"] = sc["p_rumour_oof"] >= thr
    sc.to_parquet(SCORES_PATH, index=False)
    log.info("sauvegardé : %s, %s", MODEL_PATH.name, SCORES_PATH.name)
    return sc, thr, auc


def random_baseline_mean(df, n=500):
    rum = df[df["is_rumour"]]
    y = rum["label"].map({"True": 0, "False": 1, "Unverified": 2}).to_numpy()
    pr = np.bincount(y, minlength=3) / len(y)
    from sklearn.metrics import f1_score
    s = [f1_score(y, np.random.default_rng(i).choice(3, size=len(y), p=pr), labels=[0, 1, 2], average="macro")
         for i in range(n)]
    return float(np.mean(s)), float(np.std(s))


def summary(sc, thr, auc):
    df = M.load_data()
    lines = ["RÉSUMÉ DES RÉSULTATS (leave-one-event-out partout)", ""]
    r7 = pd.read_csv(REPORTS / "results_loeo.csv")
    lines += ["Phase 7 : macro-F1 poolé, 4 classes (modèle x fenêtre)",
              r7.pivot(index="model", columns="window_min", values="macro_f1").round(3).to_string(), ""]
    r8 = pd.read_csv(REPORTS / "results_phase8.csv")
    m, s = random_baseline_mean(df)
    lines += ["Phase 8 : tâche A, B et hiérarchie",
              r8[["features", "auc_event_mean", "macro_f1_tuned", "ver_macro_f1", "macro_f1_4class_hier"]].round(3).to_string(index=False),
              f"Baseline aléatoire véracité (priors, moyenne de 500 tirages) : {m:.3f} (écart-type {s:.3f})", ""]
    q = pd.read_csv(REPORTS / "results_q1_q2.csv")
    lines += ["Phase 9 : Q1/Q2 (True vs False dans chaque événement)",
              q[["metric", "events_used", "AUC_True>False", "q_BH_pair", "p_kruskal", "q_BH_kruskal"]].round(4).to_string(index=False), ""]
    a = pd.read_csv(REPORTS / "results_anomaly.csv")
    lines += ["Phase 9 : détecteur d'anomalies", a.round(3).to_string(index=False), ""]
    lines += [f"Modèle final (tâche A, source seule) : AUC hors-événement {auc:.3f}, seuil de signalement {thr:.2f}",
              f"Threads signalés : {int(sc['flagged'].sum())}/{len(sc)} "
              f"(précision {sc.loc[sc['flagged'], 'is_rumour'].mean():.3f}, rappel {sc.loc[sc['is_rumour'], 'flagged'].mean():.3f})",
              "", config.DISCLAIMER]
    txt = "\n".join(lines)
    (REPORTS / "results_summary.txt").write_text(txt, encoding="utf-8")
    print("\n" + txt)


def run():
    sc, thr, auc = train_final()
    summary(sc, thr, auc)