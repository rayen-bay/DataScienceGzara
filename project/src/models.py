"""Phase 7 : modèles + validation leave-one-event-out (LOEO).
Tout ce qui s'apprend (scaler, TF-IDF, modèle) est ajusté DANS chaque fold d'entraînement."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from tqdm import tqdm

import config
from src.utils import get_logger

log = get_logger("models")
REPORTS = config.FIG_DIR.parent
LAB2ID = {l: i for i, l in enumerate(config.LABELS)}
ID2LAB = {i: l for l, i in LAB2ID.items()}

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception as e:  # pas installé / pas de wheel
    log.warning("LightGBM indisponible (%s) : modèle sauté.", e)
    HAS_LGBM = False

BASELINES = ["dummy_most_frequent", "dummy_stratified"]
MODELS = ["logreg_num", "rf_num", "hgb_num", "lgbm_num", "logreg_tfidf", "logreg_num_tfidf"]


def check(cond, msg, hard=True):
    if cond:
        log.info("OK : %s", msg)
    elif hard:
        raise AssertionError(f"Validation échouée : {msg}")
    else:
        log.warning("À SURVEILLER : %s", msg)


# ------------------------------------------------------------ données
def load_data() -> pd.DataFrame:
    feats = pd.read_parquet(config.FEATURES_PATH)
    texts = pd.read_parquet(config.TEXTS_PATH)
    df = feats.merge(texts, on="thread_id", how="left", validate="1:1")
    df["event"] = df["event"].astype(str)
    df["label"] = df["label"].astype(str)
    df["y"] = df["label"].map(LAB2ID)
    check(df["y"].notna().all(), "tous les labels sont dans les 4 classes")
    check(len(df) == config.PUBLISHED["n_threads"], f"{len(df)} threads")
    check(df["event"].nunique() == config.PUBLISHED["n_events"], "9 événements")
    df["y"] = df["y"].astype(int)
    for W in config.TIME_WINDOWS_MIN:
        df[f"text_w{W}"] = (df["source_text"].fillna("") + " " + df[f"replies_text_w{W}"].fillna("")).str.strip()
    return df


def window_columns(df: pd.DataFrame, W: int):
    num = [c for c in df.columns if c.startswith("src_") or c.endswith(f"_w{W}")
           and not c.startswith(("replies_text", "text_"))]
    return num, f"text_w{W}"


# ------------------------------------------------------------ modèles
def _num_linear(cols):
    pipe = Pipeline([("log", FunctionTransformer(np.log1p)), ("sc", StandardScaler())])
    return ("num", pipe, cols)


def _tfidf(text_col):
    return ("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=5000,
                                   sublinear_tf=True), text_col)


def make_pipe(name, num_cols, text_col):
    s = config.RANDOM_SEED
    if name == "dummy_most_frequent":
        pre, clf = ColumnTransformer([("num", "passthrough", num_cols)]), DummyClassifier(strategy="most_frequent")
    elif name == "dummy_stratified":
        pre, clf = ColumnTransformer([("num", "passthrough", num_cols)]), DummyClassifier(strategy="stratified", random_state=s)
    elif name == "logreg_num":
        pre = ColumnTransformer([_num_linear(num_cols)])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    elif name == "rf_num":
        pre = ColumnTransformer([("num", "passthrough", num_cols)])
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=s)
    elif name == "hgb_num":
        pre = ColumnTransformer([("num", "passthrough", num_cols)])
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced",
                                             random_state=s)
    elif name == "lgbm_num":
        pre = ColumnTransformer([("num", "passthrough", num_cols)])
        clf = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, class_weight="balanced",
                             random_state=s, verbose=-1, n_jobs=-1)
    elif name == "logreg_tfidf":
        pre = ColumnTransformer([_tfidf(text_col)])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    elif name == "logreg_num_tfidf":
        pre = ColumnTransformer([_num_linear(num_cols), _tfidf(text_col)])
        clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    else:
        raise ValueError(name)
    return Pipeline([("pre", pre), ("clf", clf)])


# ------------------------------------------------------------ métriques
def macro_present(y, p):
    """Macro-F1 seulement sur les classes présentes dans y (événements à classes manquantes)."""
    return f1_score(y, p, labels=sorted(set(y)), average="macro", zero_division=0)


def pooled_metrics(y, p) -> dict:
    labs = list(range(len(config.LABELS)))
    d = {"macro_f1": f1_score(y, p, labels=labs, average="macro", zero_division=0),
         "accuracy": accuracy_score(y, p)}
    per = f1_score(y, p, labels=labs, average=None, zero_division=0)
    d.update({f"f1_{ID2LAB[i]}": per[i] for i in labs})
    return d


# ------------------------------------------------------------ LOEO
def run_loeo(df, windows=None, models=None):
    windows = windows or config.TIME_WINDOWS_MIN
    names = BASELINES + [m for m in (models or MODELS) if m != "lgbm_num" or HAS_LGBM]
    events = sorted(df["event"].unique())
    y = df["y"].to_numpy()
    ev = df["event"].to_numpy()
    res, per_ev, oof = [], [], []
    jobs = [(W, n) for W in windows for n in names]
    for W, name in tqdm(jobs, desc="LOEO (fenêtre x modèle)"):
        num_cols, text_col = window_columns(df, W)
        X = df[num_cols + [text_col]]
        pred = np.empty(len(df), dtype=int)
        for e in events:
            te = ev == e
            pipe = make_pipe(name, num_cols, text_col)
            pipe.fit(X.loc[~te], y[~te])
            pred[te] = pipe.predict(X.loc[te])
        res.append({"window_min": W, "model": name, "n_features": len(num_cols), **pooled_metrics(y, pred)})
        for e in events:
            m = ev == e
            per_ev.append({"window_min": W, "model": name, "event": e, "n_threads": int(m.sum()),
                           "classes_present": "/".join(ID2LAB[i] for i in sorted(set(y[m]))),
                           "macro_f1_present": macro_present(y[m], pred[m]),
                           "accuracy": accuracy_score(y[m], pred[m])})
        oof.append(pd.DataFrame({"thread_id": df["thread_id"], "event": ev, "label": df["label"],
                                 "window_min": W, "model": name,
                                 "pred": [ID2LAB[i] for i in pred]}))
    res = pd.DataFrame(res)
    per_ev = pd.DataFrame(per_ev)
    mean_ev = per_ev.groupby(["window_min", "model"])["macro_f1_present"].mean().rename("mean_event_macro_f1")
    res = res.merge(mean_ev.reset_index(), on=["window_min", "model"])
    return res, per_ev, pd.concat(oof, ignore_index=True)


# ------------------------------------------------------------ rapports
def check_vs_baseline(res):
    for W, g in res.groupby("window_min"):
        base = g[g["model"].isin(BASELINES)]["macro_f1"].max()
        best = g[~g["model"].isin(BASELINES)].sort_values("macro_f1", ascending=False).iloc[0]
        check(best["macro_f1"] > base,
              f"{W} min : meilleur modèle ({best['model']}, {best['macro_f1']:.3f}) > meilleur dummy ({base:.3f})",
              hard=False)


def plot_window_curve(res):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in res.groupby("model"):
        g = g.sort_values("window_min")
        ax.plot(g["window_min"], g["macro_f1"], marker="o", label=name,
                linestyle="--" if name in BASELINES else "-")
    ax.set_xscale("log")
    ax.set_xticks(config.TIME_WINDOWS_MIN)
    ax.set_xticklabels(config.TIME_WINDOWS_MIN)
    ax.set_xlabel("Fenêtre d'observation (min)")
    ax.set_ylabel("Macro-F1 poolé (LOEO)")
    ax.set_title("Détection précoce : macro-F1 selon la fenêtre")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(alpha=.3)
    fig.tight_layout()
    path = config.FIG_DIR / "07_macro_f1_vs_window.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusion(oof, model, W):
    sub = oof[(oof["model"] == model) & (oof["window_min"] == W)]
    cm = confusion_matrix(sub["label"], sub["pred"], labels=config.LABELS, normalize="true")
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(4))
    ax.set_xticklabels(config.LABELS, rotation=30, ha="right")
    ax.set_yticks(range(4))
    ax.set_yticklabels(config.LABELS)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > .5 else "black")
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(f"{model}, {W}  min", fontsize=10)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Normalisé par ligne")
    fig.tight_layout()
    path = config.FIG_DIR / f"07_confusion_{model}_w{W}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run(windows=None, models=None, save=True):
    df = load_data()
    res, per_ev, oof = run_loeo(df, windows, models)
    check_vs_baseline(res)
    if save:
        res.to_csv(REPORTS / "results_loeo.csv", index=False, encoding="utf-8-sig")
        per_ev.to_csv(REPORTS / "results_loeo_per_event.csv", index=False, encoding="utf-8-sig")
        oof.to_parquet(config.DATA_PROCESSED / "oof_predictions.parquet", index=False)
    print("\n=== MACRO-F1 POOLÉ (LOEO) : modèle x fenêtre ===")
    print(res.pivot(index="model", columns="window_min", values="macro_f1").round(3).to_string())
    W = max(res["window_min"])
    top = (res[(res["window_min"] == W) & ~res["model"].isin(BASELINES)]
           .sort_values("macro_f1", ascending=False).iloc[0]["model"])
    print(f"\n=== F1 PAR CLASSE, {top}, {W} min ===")
    print(res[(res["model"] == top) & (res["window_min"] == W)]
          [[c for c in res.columns if c.startswith("f1_")] + ["accuracy"]].round(3).to_string(index=False))
    print(f"\n=== MACRO-F1 PAR ÉVÉNEMENT (classes présentes), {top}, {W} min ===")
    print(per_ev[(per_ev["model"] == top) & (per_ev["window_min"] == W)]
          [["event", "n_threads", "classes_present", "macro_f1_present"]].round(3).to_string(index=False))
    if save:
        print("\nFigures :", plot_window_curve(res).name, plot_confusion(oof, top, W).name)
    return res, per_ev, oof