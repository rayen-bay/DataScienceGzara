"""B1 : métadonnées des auteurs, lues dans les JSON bruts de PHEME (jamais modifiés). Résultat en cache dans interim."""
import json

import pandas as pd
from tqdm import tqdm

import config
from src import collect_pheme as cp
from src.utils import get_logger

log = get_logger("user_meta")
META_PATH = config.DATA_INTERIM / "pheme_user_meta.parquet"
TW_FMT = "%a %b %d %H:%M:%S %z %Y"          # format des dates Twitter v1.1
NUM = {"followers_count": "followers", "friends_count": "friends", "statuses_count": "statuses",
       "listed_count": "listed", "favourites_count": "favourites"}


def _row(path, thread_id, is_src):
    tw = json.loads(path.read_text(encoding="utf-8"))
    u = tw.get("user") or {}
    return {"thread_id": thread_id, "post_id": path.stem, "is_source_file": is_src,
            "user_id_json": str(u.get("id_str", "")),
            **{new: u.get(old) for old, new in NUM.items()},
            "verified": u.get("verified"), "default_profile_image": u.get("default_profile_image"),
            "has_description": bool((u.get("description") or "").strip()),
            "account_created": u.get("created_at"), "tweet_created": tw.get("created_at")}


def build(force=False):
    if META_PATH.exists() and not force:
        log.info("Métadonnées déjà en cache : %s", META_PATH.name)
        return pd.read_parquet(META_PATH)
    rows, bad = [], 0
    for t in tqdm(cp.find_thread_dirs(), desc="JSON utilisateurs"):
        folders = []
        src = cp.get_source_dir(t)
        if src:
            folders.append((src, True))
        if (t / "reactions").is_dir():
            folders.append((t / "reactions", False))
        for folder, is_src in folders:
            for f in cp.json_files(folder):
                try:
                    rows.append(_row(f, t.name, is_src))
                except Exception as e:
                    bad += 1
                    log.warning("JSON illisible %s : %s", f, e)
    df = pd.DataFrame(rows)
    df = (df.sort_values("is_source_file", ascending=False, kind="stable")
            .drop_duplicates(["thread_id", "post_id"]).reset_index(drop=True))
    for c in NUM.values():
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["verified", "default_profile_image"]:
        df[c] = df[c].fillna(False).astype(bool)
    acc = pd.to_datetime(df["account_created"], format=TW_FMT, utc=True, errors="coerce")
    twt = pd.to_datetime(df["tweet_created"], format=TW_FMT, utc=True, errors="coerce")
    df["account_age_days"] = (twt - acc).dt.total_seconds() / 86400
    df = df.drop(columns=["account_created", "tweet_created"])
    log.info("%d tweets lus, %d illisibles | followers manquants : %.2f%% | âge du compte manquant : %.2f%%",
             len(df), bad, 100 * df["followers"].isna().mean(), 100 * df["account_age_days"].isna().mean())
    config.DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_parquet(META_PATH, index=False)
    return df