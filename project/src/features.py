"""Phase 6 : features par thread, calculées uniquement sur la fenêtre [0, W min] après le tweet source.
Aucune info du futur : on filtre delay_src_s <= W*60 avant tout calcul."""
import numpy as np
import pandas as pd

import config
from src.utils import get_logger

log = get_logger("features")
P = config.DATA_PROCESSED

URL = r"https?://\S+"
# heuristiques lexicales simples (à documenter comme telles dans le rapport)
DENY = (r"(?i)\b(fake|false|hoax|untrue|not true|lie|lies|lying|bullshit|debunk\w*|"
        r"misinformation|rumou?rs?|unconfirmed|not confirmed|doubt\w*)\b")
SUPPORT = r"(?i)\b(confirm\w*|verified|official\w*|police say|reports?|breaking)\b"


def check(cond, msg, hard=True):
    if cond:
        log.info("OK : %s", msg)
    elif hard:
        raise AssertionError(f"Validation échouée : {msg}")
    else:
        log.warning("À SURVEILLER : %s", msg)


def load():
    tw = pd.read_parquet(P / "tweets.parquet")
    th = pd.read_parquet(P / "threads.parquet")
    return tw, th


def add_text_flags(tw, th):
    tw = tw.copy()
    t = tw["text"].fillna("")
    tw["n_chars"] = t.str.len()
    tw["has_q"] = t.str.contains(r"\?", regex=True)
    tw["has_excl"] = t.str.contains("!", regex=False)
    tw["has_url"] = t.str.contains(URL, regex=True)
    tw["n_mentions"] = t.str.count(r"@\w+")
    tw["n_hashtags"] = t.str.count(r"#\w+")
    tw["is_deny"] = t.str.contains(DENY, regex=True)
    tw["is_support"] = t.str.contains(SUPPORT, regex=True)
    tw["is_qrt"] = tw["interaction_type"].astype(str).eq("quote_rt")
    src_user = tw["thread_id"].map(th.set_index("thread_id")["source_user_id"])
    tw["by_source_user"] = tw["user_id"].eq(src_user)
    tw["unplaced"] = ~tw["in_structure"]
    tw["depth_f"] = tw["depth"].astype("float64")
    return tw


def source_features(tw, th):
    s = tw[tw["is_source"]].drop_duplicates("thread_id").set_index("thread_id")
    f = pd.DataFrame(index=s.index)
    f["src_n_chars"] = s["n_chars"]
    f["src_has_q"] = s["has_q"].astype(int)
    f["src_has_excl"] = s["has_excl"].astype(int)
    f["src_has_url"] = s["has_url"].astype(int)
    f["src_n_mentions"] = s["n_mentions"]
    f["src_n_hashtags"] = s["n_hashtags"]
    f["src_is_deny"] = s["is_deny"].astype(int)
    f["src_is_support"] = s["is_support"].astype(int)
    f["src_is_rt"] = s["text"].fillna("").str.match(r"(?i)^RT\s+@").astype(int)
    f["src_lang_en"] = s["lang"].astype(str).eq("en").astype(int)
    return f.reindex(th["thread_id"])


def window_features(tw, th, W):
    s = W * 60
    r = tw[(~tw["is_source"]) & (tw["delay_src_s"] <= s)].copy()   # fenêtre : pas de futur
    check(float(r["delay_src_s"].max()) <= s, f"fenêtre {W} min : aucun tweet après {s}s")
    r["delay_c"] = r["delay_src_s"].clip(lower=0)   # 1 réaction a un délai <= 0 : on la ramène à 0

    g = r.groupby("thread_id")
    f = g.agg(n_replies=("post_id", "size"), n_users=("user_id", "nunique"),
              mean_delay=("delay_c", "mean"), median_delay=("delay_c", "median"),
              first_delay=("delay_c", "min"),
              frac_q=("has_q", "mean"), frac_excl=("has_excl", "mean"),
              frac_url=("has_url", "mean"), frac_deny=("is_deny", "mean"),
              frac_support=("is_support", "mean"), frac_qrt=("is_qrt", "mean"),
              frac_by_source=("by_source_user", "mean"),
              mean_mentions=("n_mentions", "mean"), mean_chars=("n_chars", "mean"),
              n_unplaced=("unplaced", "sum"))

    main = r[r["is_main_tree"]].copy()
    main["is_direct"] = main["depth_f"].eq(1)
    m = main.groupby("thread_id").agg(n_main=("post_id", "size"),
                                      max_depth=("depth_f", "max"),
                                      frac_direct=("is_direct", "mean"))
    width = main.groupby(["thread_id", "depth_f"]).size().groupby("thread_id").max().rename("max_width")
    f = f.join(m).join(width).reindex(th["thread_id"])

    zero = ["n_replies", "n_users", "n_unplaced", "n_main", "max_depth", "max_width",
            "frac_q", "frac_excl", "frac_url", "frac_deny", "frac_support", "frac_qrt",
            "frac_by_source", "mean_mentions", "mean_chars", "frac_direct"]
    f[zero] = f[zero].fillna(0)
    for c in ["mean_delay", "median_delay", "first_delay"]:
        f[c] = f[c].fillna(s)                       # pas de réponse : délai plafonné à la fenêtre
    f["has_reply"] = (f["n_replies"] > 0).astype(int)
    f["rate_per_min"] = f["n_replies"] / W
    f["users_per_reply"] = (f["n_users"] / f["n_replies"].where(f["n_replies"] > 0)).fillna(0)
    return f.add_suffix(f"_w{W}")


def build_features(tw, th):
    tw = add_text_flags(tw, th)
    parts = [source_features(tw, th)]
    for W in config.TIME_WINDOWS_MIN:
        parts.append(window_features(tw, th, W))
    feats = pd.concat(parts, axis=1)
    meta = th.set_index("thread_id")[["event", "label", "is_rumour"]]
    out = meta.join(feats).reset_index()
    return out, tw


def build_texts(tw, th):
    """Textes par thread pour le TF-IDF de la phase 7 (à ajuster DANS chaque fold, pas ici)."""
    src = (tw[tw["is_source"]].drop_duplicates("thread_id")
           .set_index("thread_id")["text_clean"])
    out = pd.DataFrame({"source_text": src}).reindex(th["thread_id"])
    rep = tw[~tw["is_source"]].sort_values(["thread_id", "timestamp"])
    for W in config.TIME_WINDOWS_MIN:
        sub = rep[rep["delay_src_s"] <= W * 60]
        out[f"replies_text_w{W}"] = (sub.groupby("thread_id")["text_clean"]
                                     .agg(lambda x: " ".join(t for t in x if t)))
    out = out.fillna("").reset_index()
    return out


def validate(feats, th):
    W = config.TIME_WINDOWS_MIN
    check(len(feats) == len(th), f"{len(feats)} lignes (1 par thread)")
    check(feats["thread_id"].is_unique, "thread_id unique")
    feat_cols = [c for c in feats.columns if c not in ["thread_id", "event", "label", "is_rumour"]]
    check(not feats[feat_cols].isna().any().any(), f"{len(feat_cols)} features sans valeur manquante")
    for a, b in zip(W[:-1], W[1:]):
        for base in ["n_replies", "n_users", "n_main"]:
            check(bool((feats[f"{base}_w{a}"] <= feats[f"{base}_w{b}"]).all()),
                  f"{base} croît avec la fenêtre ({a} -> {b} min)")
    n_other = th.set_index("thread_id")["n_tweets"] - 1
    check(bool((feats.set_index("thread_id")[f"n_replies_w{W[-1]}"] <= n_other).all()),
          "n_replies (60 min) <= nb de réactions du thread")
    banned = {"cascade_size", "depth", "width", "duration_s", "n_tweets"}
    check(not (banned & set(feats.columns)), "aucune colonne de cascade complète dans les features")


def summary(feats):
    W = config.TIME_WINDOWS_MIN
    print("\n=== MÉDIANE DU NB DE RÉPONSES PAR LABEL ===")
    print(feats.groupby("label", observed=True)[[f"n_replies_w{w}" for w in W]].median().to_string())
    print("\n=== % DE THREADS AVEC AU MOINS 1 RÉPONSE ===")
    print((feats.groupby("label", observed=True)[[f"has_reply_w{w}" for w in W]].mean() * 100)
          .round(1).to_string())


def run(save=True):
    tw, th = load()
    feats, tw2 = build_features(tw, th)
    texts = build_texts(tw2, th)
    validate(feats, th)
    if save:
        feats.to_parquet(config.FEATURES_PATH, index=False)
        feats.to_csv(P / "features.csv", index=False, encoding="utf-8-sig")
        texts.to_parquet(config.TEXTS_PATH, index=False)
        log.info("Écrit : %s, %s", config.FEATURES_PATH.name, config.TEXTS_PATH.name)
    print("\nFeatures :", feats.shape, "| textes :", texts.shape)
    summary(feats)
    return feats, texts