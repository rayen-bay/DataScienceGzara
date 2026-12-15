"""Phase 8 bis : réponses aux remarques (sous-apprentissage, déséquilibre, sélection de variables, ensembles, réglage).
Même protocole que les phases 7 et 8 : leave-one-event-out ; tout ce qui s'apprend (rééchantillonnage, sélection,
réglage, empilement) est fait DANS les événements d'entraînement. Chaque idée est lancée UNE fois, tout est rapporté.
Tâche A = rumeur vs non-rumeur (6 425 threads) ; tâche B = véracité sur les 2 402 rumeurs. Tweet source seul."""
import time
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler

import config
from src import evaluation as E
from src import final
from src import models as M
from src import tasks as T
from src.utils import get_logger

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

log = get_logger("improve")
GROUPS = ("diag", "imb", "fs", "ens", "tune")
TXT = "source_text"
SEED = config.RANDOM_SEED
REPORTS = config.FIG_DIR.parent
REF_NAME = "LR + TF-IDF, class_weight (référence)"
EXPECTED_REF = {"A": 0.758, "B": 0.318}        # valeurs de la phase 8 (source seule), pour vérifier qu'on retombe dessus
TUNE_LOG = []


# ------------------------------------------------------------ outils
def _align(P, classes, K):
    """Remet les probabilités dans K colonnes (0 si une classe manque à l'entraînement)."""
    out = np.zeros((P.shape[0], K))
    for j, c in enumerate(classes):
        out[:, int(c)] = P[:, j]
    return out


def task_data(df, task, num):
    if task == "A":
        d = df.reset_index(drop=True)
        y, K = d["is_rumour"].astype(int).to_numpy(), 2
    else:
        d = df[df["is_rumour"]].reset_index(drop=True)
        y, K = d["label"].map(T.VER2ID).to_numpy().astype(int), 3
    return d, y, d[num + [TXT, "event"]], K          # la colonne event sert aux groupes internes, les pipelines l'ignorent


def pooled(task, y, P):
    if task == "A":
        return roc_auc_score(y, P[:, 1])
    return f1_score(y, P.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)


def loeo(d, y, X, K, factory):
    ev = d["event"].to_numpy()
    P = np.zeros((len(d), K))
    for e in sorted(set(ev)):
        te, tr = np.where(ev == e)[0], np.where(ev != e)[0]
        m = factory().fit(X.iloc[tr], y[tr])
        P[te] = _align(m.predict_proba(X.iloc[te]), m.classes_, K)
    return P


def score(task, d, y, P):
    ev = d["event"].to_numpy()
    events = sorted(set(ev))
    pred = P.argmax(1)
    if task == "A":
        p = P[:, 1]
        yhat = (p >= 0.5).astype(int)
        per = {e: roc_auc_score(y[ev == e], p[ev == e]) for e in events if len(set(y[ev == e])) == 2}
        s = {"metrique": float(np.mean(list(per.values()))), "auc_pooled": float(roc_auc_score(y, p)),
             "macro_f1_0.5": float(f1_score(y, yhat, average="macro")),
             "rappel_rumeurs": float(recall_score(y, yhat)),
             "precision_rumeurs": float(precision_score(y, yhat, zero_division=0))}
    else:
        f = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
        per = {e: M.macro_present(y[ev == e], pred[ev == e]) for e in events}
        s = {"metrique": float(f.mean()), "f1_True": float(f[0]), "f1_False": float(f[1]),
             "f1_Unverified": float(f[2]), "rappel_False": float(recall_score(y == 1, pred == 1, zero_division=0))}
    return s, per


def ci(task, y, P, n=500):
    rng = np.random.default_rng(SEED)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if task == "A" and len(set(y[i])) < 2:
            continue
        v.append(pooled(task, y[i], P[i]))
    return np.percentile(v, [2.5, 97.5])


def evaluate(name, group, task, data, factory, ref):
    d, y, X, K = data
    t0 = time.perf_counter()
    P = loeo(d, y, X, K, factory)
    s, per = score(task, d, y, P)
    lo, hi = ci(task, y, P)
    row = {"groupe": group, "config": name, **s, "IC95_pooled": f"[{lo:.3f}, {hi:.3f}]",
           "temps_s": round(time.perf_counter() - t0)}
    if ref is not None:
        sr, pr = ref
        common = [e for e in per if e in pr]
        wins = sum(per[e] > pr[e] for e in common)
        row["delta_ref"] = s["metrique"] - sr["metrique"]
        row["victoires"] = f"{wins}/{len(common)}"
        row["retenu"] = "oui" if (row["delta_ref"] > 0.01 and wins >= int(np.ceil(2 * len(common) / 3))) else "non"
    return row, (s, per)


# ------------------------------------------------------------ modèles maison (ensembles, réglage)
class WeightedXGB(BaseEstimator, ClassifierMixin):
    """XGBoost avec poids équilibrés (pas de class_weight natif en multiclasse)."""
    def __init__(self, seed=SEED):
        self.seed = seed

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.m_ = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                                colsample_bytree=0.8, random_state=self.seed, n_jobs=-1, verbosity=0)
        self.m_.fit(X, np.searchsorted(self.classes_, y), sample_weight=compute_sample_weight("balanced", y))
        return self

    def predict_proba(self, X):
        return self.m_.predict_proba(X)


class SoftVote:
    """Vote souple : moyenne des probabilités. Avec bootstrap=True et le même modèle répété, c'est du bagging."""
    def __init__(self, factories, bootstrap=False):
        self.factories, self.bootstrap = factories, bootstrap

    def fit(self, X, y):
        rng = np.random.default_rng(SEED)
        self.K = int(y.max()) + 1
        self.classes_ = np.arange(self.K)
        self.models_ = []
        for f in self.factories:
            idx = rng.integers(0, len(y), len(y)) if self.bootstrap else np.arange(len(y))
            self.models_.append(f().fit(X.iloc[idx], y[idx]))
        return self

    def predict_proba(self, X):
        return sum(_align(m.predict_proba(X), m.classes_, self.K) for m in self.models_) / len(self.models_)


class Stack:
    """Empilement : le méta-modèle apprend sur des probabilités hors-pli, calculées avec des plis groupés par ÉVÉNEMENT."""
    def __init__(self, factories):
        self.factories = factories

    def fit(self, X, y):
        self.K = int(y.max()) + 1
        self.classes_ = np.arange(self.K)
        groups = X["event"].to_numpy()
        oof = np.zeros((len(y), self.K * len(self.factories)))
        for a, b in GroupKFold(n_splits=4).split(X, y, groups):
            for j, f in enumerate(self.factories):
                m = f().fit(X.iloc[a], y[a])
                oof[b, j * self.K:(j + 1) * self.K] = _align(m.predict_proba(X.iloc[b]), m.classes_, self.K)
        self.meta_ = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(oof, y)
        self.base_ = [f().fit(X, y) for f in self.factories]
        return self

    def predict_proba(self, X):
        Z = np.hstack([_align(m.predict_proba(X), m.classes_, self.K) for m in self.base_])
        return _align(self.meta_.predict_proba(Z), self.meta_.classes_, self.K)


class Tuned:
    """Réglage imbriqué : la grille est évaluée par un découpage interne groupé par événement, sur les seuls événements
    d'entraînement ; l'événement testé n'est jamais vu."""
    def __init__(self, name, builder, grid, metric):
        self.name, self.builder, self.grid, self.metric = name, builder, grid, metric

    def fit(self, X, y):
        self.K = int(y.max()) + 1
        self.classes_ = np.arange(self.K)
        groups = X["event"].to_numpy()
        best, best_s = None, -np.inf
        for params in self.grid:
            oof = np.zeros((len(y), self.K))
            for a, b in GroupKFold(n_splits=4).split(X, y, groups):
                m = self.builder(**params).fit(X.iloc[a], y[a])
                oof[b] = _align(m.predict_proba(X.iloc[b]), m.classes_, self.K)
            s = self.metric(y, oof)
            if s > best_s:
                best, best_s = params, s
        TUNE_LOG.append((self.name, str(best)))
        self.model_ = self.builder(**best).fit(X, y)
        return self

    def predict_proba(self, X):
        return _align(self.model_.predict_proba(X), self.model_.classes_, self.K)


# ------------------------------------------------------------ configurations testées
def build_configs(num, task):
    s = SEED

    def tf(ngram=(1, 2)):
        return TfidfVectorizer(ngram_range=ngram, min_df=3, max_features=5000, sublinear_tf=True)

    def pre(ngram=(1, 2), kbest=None):
        txt = tf(ngram) if kbest is None else Pipeline([("tfidf", tf(ngram)), ("sel", SelectKBest(chi2, k=kbest))])
        return ColumnTransformer([M._num_linear(num), ("txt", txt, TXT)])

    def lr(C=1.0, cw="balanced", ngram=(1, 2), kbest=None, sampler=None):
        steps = [("pre", pre(ngram, kbest))]
        if sampler is not None:
            steps.append(("sampler", sampler))          # appliqué à l'entraînement seulement (imblearn)
        steps.append(("clf", LogisticRegression(C=C, class_weight=cw, max_iter=2000)))
        return (ImbPipeline if sampler is not None else Pipeline)(steps)

    def rf(max_depth=None, leaf=3):
        return Pipeline([("pre", ColumnTransformer([("num", "passthrough", num)])),
                         ("clf", RandomForestClassifier(n_estimators=300, max_depth=max_depth, min_samples_leaf=leaf,
                                                        class_weight="balanced_subsample", n_jobs=-1, random_state=s))])

    ref = lambda: M.make_pipe("logreg_num_tfidf", num, TXT)
    hgb = lambda: M.make_pipe("hgb_num", num, TXT)
    if task == "A":
        metric = lambda y, P: roc_auc_score(y, P[:, 1])
    else:
        metric = lambda y, P: f1_score(y, P.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
    grid_lr = [{"C": C, "ngram": ng} for C in (0.1, 0.5, 2.0) for ng in ((1, 1), (1, 2))]
    grid_rf = [{"max_depth": dp, "leaf": lf} for dp in (4, 8, None) for lf in (3, 10)]

    ens = [("forêt aléatoire (numérique)", rf), ("HistGradientBoosting (numérique)", hgb)]
    if HAS_XGB:
        ens.append(("XGBoost (numérique)", lambda: Pipeline([("pre", ColumnTransformer([("num", "passthrough", num)])),
                                                             ("clf", WeightedXGB())])))
    ens += [("SVM linéaire calibré", lambda: Pipeline([("pre", pre()), ("clf", CalibratedClassifierCV(
                LinearSVC(C=0.3, class_weight="balanced"), cv=3))])),
            ("vote souple LR+RF+HGB", lambda: SoftVote([ref, rf, hgb])),
            ("empilement LR+RF+HGB", lambda: Stack([ref, rf, hgb])),
            ("bagging de 10 LR", lambda: SoftVote([ref] * 10, bootstrap=True))]
    return {
        "ref": ref,
        "imb": [("LR sans correction", lambda: lr(cw=None)),
                ("LR + sur-échantillonnage aléatoire", lambda: lr(cw=None, sampler=RandomOverSampler(random_state=s))),
                ("LR + SMOTE", lambda: lr(cw=None, sampler=SMOTE(random_state=s))),
                ("LR + sous-échantillonnage aléatoire", lambda: lr(cw=None, sampler=RandomUnderSampler(random_state=s)))],
        "fs": [("numérique seul (LR)", lambda: M.make_pipe("logreg_num", num, TXT)),
               ("texte seul (TF-IDF)", lambda: M.make_pipe("logreg_tfidf", num, TXT)),
               ("sélection chi2, 200 termes", lambda: lr(kbest=200)),
               ("sélection chi2, 500 termes", lambda: lr(kbest=500)),
               ("sélection chi2, 1000 termes", lambda: lr(kbest=1000)),
               ("régularisation L1", lambda: Pipeline([("pre", pre()), ("clf", OneVsRestClassifier(
                   LogisticRegression(penalty="l1", solver="liblinear", C=0.5, class_weight="balanced", max_iter=1000)))]))],
        "ens": ens,
        "tune": [("LR réglée (C, n-grammes ; imbriqué)",
                  lambda: Tuned("LR", lambda **p: lr(C=p["C"], ngram=p["ngram"]), grid_lr, metric)),
                 ("RF réglée (profondeur, feuille ; imbriqué)",
                  lambda: Tuned("RF", lambda **p: rf(max_depth=p["max_depth"], leaf=p["leaf"]), grid_rf, metric))],
    }


# ------------------------------------------------------------ diagnostics
def diag_underfit(df, num, ref):
    """Sous-apprentissage ? On compare le score en échantillon, le découpage aléatoire et le leave-one-event-out."""
    rows = []
    for task, nom in (("A", "AUC rumeur/non-rumeur"), ("B", "macro-F1 véracité")):
        d, y, X, K = task_data(df, task, num)
        ev = d["event"].to_numpy()
        P, tr_sc = np.zeros((len(d), K)), []
        for e in sorted(set(ev)):
            te, tr = np.where(ev == e)[0], np.where(ev != e)[0]
            m = ref().fit(X.iloc[tr], y[tr])
            P[te] = _align(m.predict_proba(X.iloc[te]), m.classes_, K)
            tr_sc.append(pooled(task, y[tr], _align(m.predict_proba(X.iloc[tr]), m.classes_, K)))
        if task == "A":
            yr, pr = E.random_cv_taskA(df, num, TXT)
            rnd = roc_auc_score(yr, pr)
        else:
            yr, pr = E.random_cv_taskB(df, num, TXT)
            rnd = E.macro3(yr, pr)
        rows.append({"tâche": nom, "entraînement (en échantillon)": np.mean(tr_sc),
                     "découpage aléatoire 5 plis": rnd, "hors événement (LOEO)": pooled(task, y, P)})
    t = pd.DataFrame(rows)
    print("\n=== SOUS-APPRENTISSAGE ? score d'entraînement, découpage aléatoire, hors événement ===")
    print(t.round(3).to_string(index=False))
    for r in rows:
        gap = r["entraînement (en échantillon)"] - r["hors événement (LOEO)"]
        print(f"- {r['tâche']} : écart entraînement - hors événement = {gap:+.3f}. "
              + ("Le modèle apprend bien les données vues : le problème est la généralisation à un nouvel événement, pas la capacité."
                 if r["entraînement (en échantillon)"] > 0.8 else "Le score d'entraînement est aussi bas : sous-apprentissage possible."))
    t.to_csv(REPORTS / "results_underfitting.csv", index=False, encoding="utf-8-sig")


def learning_curve(df, num, ref, ks=(1, 2, 4, 6, 8), reps=2):
    """Score hors événement selon le nombre d'événements d'entraînement (tirés au hasard, 2 répétitions)."""
    rng = np.random.default_rng(SEED)
    out = []
    for task in ("A", "B"):
        d, y, X, K = task_data(df, task, num)
        ev = d["event"].to_numpy()
        events = sorted(set(ev))
        for k in ks:
            vals = []
            for _ in range(reps):
                P, done = np.zeros((len(d), K)), np.zeros(len(d), bool)
                for e in events:
                    te = ev == e
                    others = [x for x in events if x != e]
                    tr = np.where(np.isin(ev, rng.choice(others, size=min(k, len(others)), replace=False)))[0]
                    if len(np.unique(y[tr])) < K:
                        continue
                    m = ref().fit(X.iloc[tr], y[tr])
                    P[te] = _align(m.predict_proba(X.iloc[np.where(te)[0]]), m.classes_, K)
                    done |= te
                if done.any() and (task == "B" or len(set(y[done])) == 2):
                    vals.append(pooled(task, y[done], P[done]))
            out.append({"tâche": task, "événements d'entraînement": k, "score": float(np.mean(vals)) if vals else np.nan})
    t = pd.DataFrame(out)
    print("\n=== COURBE D'APPRENTISSAGE (hors événement, selon le nombre d'événements d'entraînement) ===")
    print(t.pivot(index="événements d'entraînement", columns="tâche", values="score").round(3).to_string())
    base, _ = final.random_baseline_mean(df)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, task, titre, ref_line in zip(axes, ("A", "B"), ("A : AUC rumeur/non-rumeur", "B : macro-F1 véracité"), (0.5, base)):
        s = t[t["tâche"] == task]
        ax.plot(s["événements d'entraînement"], s["score"], marker="o")
        ax.axhline(ref_line, ls="--", color="gray", lw=1)
        ax.set_xlabel("Nombre d'événements d'entraînement")
        ax.set_ylabel("Score hors événement")
        ax.set_title(titre, fontsize=10)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "14_learning_curve.png", dpi=150)
    plt.close(fig)
    t.to_csv(REPORTS / "results_learning_curve.csv", index=False, encoding="utf-8-sig")


def perm_importance(df, num):
    """Importance par permutation des 10 variables numériques du tweet source (tâche A), sur l'événement testé."""
    d, y, X, K = task_data(df, "A", num)
    ev = d["event"].to_numpy()
    imps = []
    for e in sorted(set(ev)):
        te = ev == e
        if len(set(y[te])) < 2:
            continue
        rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                    n_jobs=-1, random_state=SEED).fit(d.loc[~te, num], y[~te])
        r = permutation_importance(rf, d.loc[te, num], y[te], scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=-1)
        imps.append(r.importances_mean)
    imp = pd.DataFrame(imps, columns=num)
    out = pd.DataFrame({"chute_AUC_moyenne": imp.mean(), "ecart_type_entre_evenements": imp.std(),
                        "evenements_ou_>0": (imp > 0).sum()}).sort_values("chute_AUC_moyenne", ascending=False)
    print(f"\n=== IMPORTANCE PAR PERMUTATION (tâche A, forêt sur variables numériques, {len(imps)} événements testés) ===")
    print(out.round(4).to_string())
    out.to_csv(REPORTS / "results_permutation_importance.csv", encoding="utf-8-sig")


# ------------------------------------------------------------ affichage et exécution
def show(task, rows, base, base_sd):
    t = pd.DataFrame(rows)
    titre = ("TÂCHE A : rumeur contre non-rumeur (métrique = AUC moyenne par événement)" if task == "A" else
             f"TÂCHE B : véracité (métrique = macro-F1 poolée ; hasard = {base:.3f} +/- {base_sd:.3f})")
    extra = (["auc_pooled", "macro_f1_0.5", "rappel_rumeurs", "precision_rumeurs"] if task == "A" else
             ["f1_True", "f1_False", "f1_Unverified", "rappel_False"])
    cols = [c for c in ["groupe", "config", "metrique", "delta_ref", "victoires", "retenu", "IC95_pooled"] + extra + ["temps_s"]
            if c in t.columns]
    print(f"\n=== {titre} ===")
    print(t[cols].round(3).to_string(index=False))
    print("retenu = gain de plus de 0,01 sur la référence ET meilleur dans au moins 2/3 des événements.")
    t.to_csv(REPORTS / f"results_improvements_{task}.csv", index=False, encoding="utf-8-sig")


def run(groups=GROUPS, tasks=("A", "B")):
    df = M.load_data()
    num = [c for c in df.columns if c.startswith("src_")]
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    base, base_sd = final.random_baseline_mean(df)
    if "diag" in groups:
        ref = build_configs(num, "A")["ref"]
        diag_underfit(df, num, ref)
        learning_curve(df, num, ref)
        perm_importance(df, num)
    for task in tasks:
        cfgs = build_configs(num, task)
        data = task_data(df, task, num)
        ref_row, ref_res = evaluate(REF_NAME, "référence", task, data, cfgs["ref"], None)
        M.check(abs(ref_row["metrique"] - EXPECTED_REF[task]) < 0.02,
                f"tâche {task} : la référence ({ref_row['metrique']:.3f}) retombe sur la phase 8 ({EXPECTED_REF[task]})", hard=False)
        ref_row.update(delta_ref=0.0, victoires="-", retenu="-")
        rows = [ref_row]
        for g in ("imb", "fs", "ens", "tune"):
            if g not in groups:
                continue
            for name, factory in cfgs[g]:
                try:
                    row, _ = evaluate(name, g, task, data, factory, ref_res)
                    rows.append(row)
                    log.info("tâche %s | %s | %.3f (%d s)", task, name, row["metrique"], row["temps_s"])
                except Exception as e:
                    log.error("tâche %s | %s : ÉCHEC (%s)", task, name, e)
                    rows.append({"groupe": g, "config": name, "metrique": np.nan, "retenu": f"échec : {str(e)[:60]}"})
        show(task, rows, base, base_sd)
    if TUNE_LOG:
        print("\n=== HYPERPARAMÈTRES CHOISIS PAR PLI (réglage imbriqué) ===")
        for (nom, params), n in sorted(Counter(TUNE_LOG).items()):
            print(f"{nom} : {params} -> choisi dans {n} plis")
    print("\nSignal, pas verdict : une vérification humaine reste nécessaire.")