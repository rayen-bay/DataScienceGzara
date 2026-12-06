"""Phase 5 : tables finales (tidy) dans data/processed.
Lit interim (nettoyé en phase 4), n'invente rien : on dénormalise (event/label) et on documente."""
import pandas as pd

import config
from src.utils import get_logger

log = get_logger("tidy")

KEY = ["thread_id", "post_id"]
I = config.DATA_INTERIM
P = config.DATA_PROCESSED
OUT = {n: P / f"{n}.parquet" for n in ["tweets", "edges", "threads"]}

DESCRIPTIONS = {
    # communes
    "thread_id": "id du thread (= id du tweet source)",
    "post_id": "id du tweet",
    "event": "événement PHEME",
    "label": "True / False / Unverified / Non-rumour (niveau thread)",
    "user_id": "auteur du tweet",
    "parent_post_id": "tweet auquel il répond dans structure.json",
    "depth": "profondeur dans l'arbre (source = 0) ; vide si hors structure.json",
    "is_main_tree": "dans l'arbre sous le tweet source",
    "is_detached_root": "tweet racine sans parent, hors arbre principal",
    "interaction_type": "source / reply / quote_rt / detached_reply / unplaced_reply (heuristique)",
    # tweets
    "text": "texte brut",
    "text_clean": "texte sans URLs (emojis et négations gardés)",
    "in_reply_to_status_id": "champ in_reply_to du tweet",
    "lang": "langue détectée par Twitter",
    "is_source": "tweet source du thread",
    "timestamp": "date de création (UTC)",
    "is_short": "texte brut court (< SHORT_TWEET_CHARS)",
    "is_empty_clean": "texte vide après retrait des URLs",
    "is_repeated_in_thread": "même texte déjà vu plus tôt dans le thread",
    "delay_src_s": "secondes depuis le tweet source",
    "in_structure": "présent dans structure.json",
    # edges
    "top_root_id": "racine de niveau supérieur dont descend le noeud",
    "key_repaired": "clé abîmée de structure.json réparée",
    "has_file": "le noeud a un fichier tweet",
    "delay_s": "secondes entre parent et enfant",
    # threads
    "kind": "dossier d'origine : rumours / non-rumours",
    "is_rumour": "kind == rumours",
    "n_files_raw": "fichiers tweets avant dédoublonnage",
    "n_tweets": "tweets après dédoublonnage (tous, même hors arbre)",
    "n_dup_removed": "doublons supprimés",
    "n_struct_nodes": "noeuds dans structure.json",
    "n_roots": "racines de niveau supérieur dans structure.json",
    "thread_root_in_structure": "le tweet source est une racine de structure.json",
    "n_detached_roots": "racines autres que le tweet source",
    "cascade_size": "noeuds de l'arbre principal (source incluse)",
    "width": "max de noeuds sur un même niveau (arbre principal)",
    "n_detached_nodes": "noeuds de structure hors arbre principal",
    "n_unavailable_nodes": "noeuds de structure sans fichier",
    "n_unplaced_tweets": "tweets avec fichier mais hors structure.json",
    "n_short": "nombre de tweets courts",
    "is_partial": "thread avec au moins un trou (détaché / sans fichier / hors structure)",
    "source_user_id": "auteur du tweet source",
    "source_ts": "date du tweet source (UTC)",
    "n_users": "utilisateurs distincts dans le thread",
    "duration_s": "secondes entre le tweet source et le dernier tweet",
}


def load_interim():
    tw = pd.read_parquet(I / "pheme_tweets_clean.parquet")
    e = pd.read_parquet(I / "pheme_edges_clean.parquet")
    th = pd.read_parquet(I / "pheme_threads_clean.parquet")
    return tw, e, th


def tidy_threads(th, tw):
    th = th.copy()
    th["is_rumour"] = th["kind"].eq("rumours")
    src = tw[tw["is_source"]].drop_duplicates("thread_id").set_index("thread_id")
    th["source_user_id"] = th["thread_id"].map(src["user_id"])
    th["source_ts"] = th["thread_id"].map(src["timestamp"])
    last = tw.groupby("thread_id")["timestamp"].max()
    th["duration_s"] = (th["thread_id"].map(last) - th["source_ts"]).dt.total_seconds()
    th["n_users"] = th["thread_id"].map(tw.groupby("thread_id")["user_id"].nunique()).astype(int)
    for c in ["event", "kind", "label"]:
        th[c] = th[c].astype("category")
    return th.sort_values("thread_id").reset_index(drop=True)


def tidy_tweets(tw, th):
    tw = tw.copy()
    meta = th.set_index("thread_id")
    tw["event"] = tw["thread_id"].map(meta["event"]).astype("category")
    tw["label"] = tw["thread_id"].map(meta["label"]).astype("category")
    tw["depth"] = tw["depth"].astype("Int64")
    for c in ["interaction_type", "lang"]:
        tw[c] = tw[c].astype("category")
    first = ["thread_id", "post_id", "event", "label", "user_id", "timestamp", "delay_src_s",
             "depth", "parent_post_id", "interaction_type", "is_source", "in_structure"]
    return tw[first + [c for c in tw.columns if c not in first]]


def tidy_edges(e, th):
    e = e.copy()
    meta = th.set_index("thread_id")
    e["event"] = e["thread_id"].map(meta["event"]).astype("category")
    e["label"] = e["thread_id"].map(meta["label"]).astype("category")
    e["interaction_type"] = e["interaction_type"].astype("category")
    first = ["thread_id", "post_id", "parent_post_id", "event", "label", "depth"]
    return e[first + [c for c in e.columns if c not in first]]


def data_dictionary(tables: dict) -> pd.DataFrame:
    rows, missing = [], []
    for name, df in tables.items():
        for c in df.columns:
            if c not in DESCRIPTIONS:
                missing.append(f"{name}.{c}")
            rows.append({"table": name, "colonne": c, "type": str(df[c].dtype),
                         "description": DESCRIPTIONS.get(c, "")})
    if missing:
        raise AssertionError(f"Colonnes sans description : {missing}")
    return pd.DataFrame(rows)


def check(cond, msg, hard=True):
    if cond:
        log.info("OK : %s", msg)
    elif hard:
        raise AssertionError(f"Validation échouée : {msg}")
    else:
        log.warning("À SURVEILLER : %s", msg)


def validate(tw, e, th):
    pub = config.PUBLISHED
    check(not tw.duplicated(KEY).any(), "tweets : clé unique")
    check(not e.duplicated(KEY).any(), "arêtes : clé unique")
    check(len(th) == pub["n_threads"], f"{len(th)} threads")
    check(len(tw) + int(th["n_dup_removed"].sum()) == pub["n_tweets"], "tweets + doublons = 105 354")
    for lab in config.LABELS:
        n = int((th["label"] == lab).sum())
        check(n == pub[lab], f"label {lab} : {n} (publié {pub[lab]})")
    check(int(th["is_rumour"].sum()) == pub["n_rumours"], "2 402 threads de rumeurs")
    check(int(tw["is_source"].sum()) == len(th), "exactement 1 tweet source par thread")
    check(tw["thread_id"].isin(th["thread_id"]).all(), "tous les tweets ont un thread")
    check(th["event"].nunique() == pub["n_events"], f"{th['event'].nunique()} événements", hard=False)
    check(bool((th["duration_s"] >= 0).all()), "durées >= 0", hard=False)


def run(save: bool = True):
    tw, e, th = load_interim()
    th = tidy_threads(th, tw)
    tw = tidy_tweets(tw, th)
    e = tidy_edges(e, th)
    validate(tw, e, th)
    tables = {"tweets": tw, "edges": e, "threads": th}
    dd = data_dictionary(tables)
    if save:
        P.mkdir(parents=True, exist_ok=True)
        for n, df in tables.items():
            df.to_parquet(OUT[n], index=False)
        th.to_csv(P / "threads.csv", index=False, encoding="utf-8-sig")
        dd.to_csv(P / "data_dictionary.csv", index=False, encoding="utf-8-sig")
        log.info("Écrit dans %s", P)
    print("\n=== THREADS PAR ÉVÉNEMENT x LABEL ===")
    print(pd.crosstab(th["event"], th["label"], margins=True).to_string())
    print("\nTailles :", {n: df.shape for n, df in tables.items()})
    return tw, e, th