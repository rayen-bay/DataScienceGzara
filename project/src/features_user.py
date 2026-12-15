"""B1 : features d'auteur (source) et d'utilisateurs répondants (fenêtres 1/5/15/60 min). Sans fuite :
on ne garde que les réponses avec delay_src_s <= W*60."""
import numpy as np
import pandas as pd

import config
from src import user_meta
from src.models import check
from src.utils import get_logger

log = get_logger("features_user")
P = config.DATA_PROCESSED
KEY = ["thread_id", "post_id"]
USER_FEATS_PATH = P / "features_user.parquet"


def prepare():
    um = user_meta.build()
    tw = pd.read_parquet(P / "tweets.parquet", columns=KEY + ["user_id", "is_source", "delay_src_s"])
    d = tw.merge(um.drop(columns=["is_source_file"]), on=KEY, how="left", validate="1:1")
    check(d["followers"].notna().mean() > 0.99, f"métadonnées trouvées pour {d['followers'].notna().mean():.2%} des tweets", hard=False)
    same = (d["user_id"].astype(str) == d["user_id_json"]).mean()
    check(same > 0.99, f"user_id du JSON = user_id des tables ({same:.2%})", hard=False)
    for c in ["followers", "friends", "statuses", "listed"]:
        d[f"log_{c}"] = np.log1p(d[c].fillna(0).clip(lower=0))
    age = d["account_age_days"].clip(lower=0).fillna(0)
    d["log_age"] = np.log1p(age)
    d["new_acct"] = (age < 90).astype(float)
    d["verified_f"] = d["verified"].astype(float)
    d["default_img"] = d["default_profile_image"].astype(float)
    d["has_desc"] = d["has_description"].astype(float)
    d["log_ratio"] = np.log1p(d["followers"].fillna(0).clip(lower=0) / (d["friends"].fillna(0).clip(lower=0) + 1))
    return d


def source_author(d, ids):
    s = d[d["is_source"]].drop_duplicates("thread_id").set_index("thread_id")
    f = pd.DataFrame({"au_log_followers": s["log_followers"], "au_log_friends": s["log_friends"],
                      "au_log_statuses": s["log_statuses"], "au_log_listed": s["log_listed"],
                      "au_verified": s["verified_f"], "au_log_age_days": s["log_age"],
                      "au_default_img": s["default_img"], "au_has_desc": s["has_desc"],
                      "au_log_ratio": s["log_ratio"]})
    return f.reindex(ids)


def reply_users(d, ids, W):
    r = d[(~d["is_source"]) & (d["delay_src_s"] <= W * 60)]
    check(float(r["delay_src_s"].max()) <= W * 60, f"fenêtre {W} min : aucune réponse après {W * 60}s")
    f = r.groupby("thread_id").agg(
        ru_mean_log_followers=("log_followers", "mean"), ru_max_log_followers=("log_followers", "max"),
        ru_frac_verified=("verified_f", "mean"), ru_n_verified=("verified_f", "sum"),
        ru_mean_log_age=("log_age", "mean"), ru_frac_new=("new_acct", "mean"),
        ru_mean_log_statuses=("log_statuses", "mean"), ru_frac_default_img=("default_img", "mean"))
    return f.reindex(ids).fillna(0).add_suffix(f"_w{W}")


def run():
    d = prepare()
    th = pd.read_parquet(P / "threads.parquet")[["thread_id", "label", "event"]]
    ids = th["thread_id"]
    f = pd.concat([source_author(d, ids)] + [reply_users(d, ids, W) for W in config.TIME_WINDOWS_MIN], axis=1)
    n_na = int(f.isna().any(axis=1).sum())
    if n_na:
        log.warning("%d threads avec une valeur manquante dans les features d'auteur : remplies par 0", n_na)
    f = f.fillna(0)
    check(len(f) == len(th), f"{len(f)} lignes (1 par thread)")
    f.index.name = "thread_id"
    out = f.reset_index()
    out.to_parquet(USER_FEATS_PATH, index=False)
    s = out.merge(th, on="thread_id")
    g = s.groupby("label")
    print("\n=== AUTEUR DU TWEET SOURCE, par label (descriptif) ===")
    print(pd.DataFrame({"followers (médiane)": g["au_log_followers"].median().map(np.expm1).round(0),
                        "% vérifiés": (g["au_verified"].mean() * 100).round(1),
                        "âge du compte, jours (médiane)": g["au_log_age_days"].median().map(np.expm1).round(0)}).to_string())
    print("\nFeatures utilisateur :", out.shape)
    return out