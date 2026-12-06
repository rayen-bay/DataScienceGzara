"""Lecture brute de PHEME -> 3 tables 'interim' (le raw n'est jamais modifié).

- tweets_raw  : 1 ligne par fichier tweet (source + reactions)
- edges_raw   : 1 ligne par noeud de structure.json (post_id, parent_post_id, depth)
- threads_raw : 1 ligne par thread (event, kind, label, infos sur l'arbre)

On ne nettoie rien ici (c'est la phase 4) : on lit et on garde tout, anomalies comprises.
Schéma confirmé en phase 2 : tweet JSON avec id_str, created_at, text, user.id_str,
in_reply_to_status_id_str ; structure.json = dict imbriqué, feuilles = [].
"""
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import config
from src import collect_pheme as cp
from src.utils import get_logger

log = get_logger("pheme_parse")

TWITTER_DATE_FMT = "%a %b %d %H:%M:%S %z %Y"   # ex: Wed Jan 07 11:06:08 +0000 2015
TWEETS_RAW = config.DATA_INTERIM / "pheme_tweets_raw.parquet"
EDGES_RAW = config.DATA_INTERIM / "pheme_edges_raw.parquet"
THREADS_RAW = config.DATA_INTERIM / "pheme_threads_raw.parquet"

EDGE_COLS = ["thread_id", "post_id", "parent_post_id", "depth"]


def walk_structure(struct: dict):
    """Parcourt structure.json sans récursion. Donne (post_id, parent_post_id, depth).
    La racine a parent None et depth 0."""
    stack = [(str(k), None, 0, v) for k, v in struct.items()]
    while stack:
        node, parent, depth, children = stack.pop()
        yield node, parent, depth
        if isinstance(children, dict):
            stack.extend((str(c), node, depth + 1, sub) for c, sub in children.items())
        elif children:  # une feuille doit être [] ; sinon schéma inattendu
            log.warning("Feuille inattendue sous le noeud %s : %r", node, children)


def _read_json(path: Path):
    """Lit un json, renvoie None si illisible (on compte, on ne plante pas)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tweet_row(thread_id: str, path: Path, is_source: bool):
    tw = _read_json(path)
    if not isinstance(tw, dict):
        return None
    user = tw.get("user") or {}
    return {
        "thread_id": thread_id,
        "post_id": str(tw.get("id_str") or path.stem),
        "file_id": path.stem,
        "user_id": user.get("id_str"),
        "text": tw.get("text"),
        "created_at": tw.get("created_at"),
        "in_reply_to_status_id": tw.get("in_reply_to_status_id_str"),
        "lang": tw.get("lang"),
        "is_source": is_source,
    }


def parse_thread(t: Path):
    """Lit un thread -> (liste de tweets, liste d'arêtes, dict méta)."""
    thread_id = t.name
    event, kind = cp.infer_event_and_kind(t)
    ann = _read_json(t / "annotation.json") or {}
    label = cp.derive_label(ann, kind)
    struct = _read_json(t / "structure.json")

    tweets, bad = [], 0
    for folder, is_source in [(cp.get_source_dir(t), True), (t / "reactions", False)]:
        if folder is None or not folder.is_dir():
            continue
        for f in cp.json_files(folder):          # json_files ignore les '._xxx.json' de macOS
            row = _tweet_row(thread_id, f, is_source)
            if row is None:
                bad += 1
            else:
                tweets.append(row)

    edges = []
    if isinstance(struct, dict):
        edges = [{"thread_id": thread_id, "post_id": n, "parent_post_id": p, "depth": d}
                 for n, p, d in walk_structure(struct)]
    else:
        log.warning("structure.json illisible : %s", t)

    roots = [e["post_id"] for e in edges if e["parent_post_id"] is None]
    meta = {
        "thread_id": thread_id, "event": event, "kind": kind, "label": label,
        "struct_ok": isinstance(struct, dict),
        "n_roots": len(roots),
        "root_id": roots[0] if len(roots) == 1 else None,
        "root_is_thread_id": roots == [thread_id],
        "n_struct_nodes": len(edges),
        "n_dup_nodes": len(edges) - len({e["post_id"] for e in edges}),
        "n_files": len(tweets),
        "n_bad_json": bad,
    }
    return tweets, edges, meta


def build_raw_tables(force: bool = False):
    """Construit (ou relit) les 3 tables interim. 1ère fois : 1 à 3 minutes."""
    config.DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    if not force and all(p.exists() for p in (TWEETS_RAW, EDGES_RAW, THREADS_RAW)):
        log.info("Tables interim déjà présentes, relecture (force=True pour refaire).")
        return (pd.read_parquet(TWEETS_RAW), pd.read_parquet(EDGES_RAW),
                pd.read_parquet(THREADS_RAW))

    all_tweets, all_edges, metas = [], [], []
    for t in tqdm(cp.find_thread_dirs(), desc="Lecture des threads"):
        tw, ed, meta = parse_thread(t)
        all_tweets += tw
        all_edges += ed
        metas.append(meta)

    tweets = pd.DataFrame(all_tweets)
    edges = pd.DataFrame(all_edges, columns=EDGE_COLS)
    threads = pd.DataFrame(metas)

    # dates en UTC (le format Twitter contient déjà +0000) ; on compte les ratés
    tweets["timestamp"] = pd.to_datetime(tweets["created_at"], format=TWITTER_DATE_FMT,
                                         utc=True, errors="coerce")

    # --- vérifications (warnings clairs, pas de silence)
    if len(tweets) != config.PUBLISHED["n_tweets"]:
        log.warning("Tweets lus = %d, publié = %d", len(tweets), config.PUBLISHED["n_tweets"])
    if threads["n_bad_json"].sum():
        log.warning("%d fichiers tweet illisibles (ignorés mais comptés)", threads["n_bad_json"].sum())
    n_nat = int(tweets["timestamp"].isna().sum())
    if n_nat:
        log.warning("%d dates non parsées (NaT)", n_nat)
    n_diff = int((tweets["post_id"] != tweets["file_id"]).sum())
    if n_diff:
        log.warning("%d tweets dont id_str != nom du fichier", n_diff)

    tweets.to_parquet(TWEETS_RAW, index=False)
    edges.to_parquet(EDGES_RAW, index=False)
    threads.to_parquet(THREADS_RAW, index=False)
    log.info("Sauvegardé dans %s : tweets=%d, arêtes=%d, threads=%d",
             config.DATA_INTERIM, len(tweets), len(edges), len(threads))
    return tweets, edges, threads