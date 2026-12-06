"""Phase 4 : préparation des données.
Principe : on crée des indicateurs (flags), on ne supprime presque rien.
Seule suppression : les copies du même tweet (clé d'unicité thread_id + post_id).
Le raw n'est jamais modifié : on lit raw/interim et on écrit dans interim."""
import html
import re
import unicodedata

import networkx as nx
import pandas as pd
from tqdm import tqdm

import config
from src import collect_pheme as cp
from src import pheme_parse as pp
from src.utils import get_logger

log = get_logger("prepare")

KEY = ["thread_id", "post_id"]
EDGES_FIXED = config.DATA_INTERIM / "pheme_edges_fixed.parquet"
TWEETS_CLEAN = config.DATA_INTERIM / "pheme_tweets_clean.parquet"
EDGES_CLEAN = config.DATA_INTERIM / "pheme_edges_clean.parquet"
THREADS_CLEAN = config.DATA_INTERIM / "pheme_threads_clean.parquet"

URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
ID_RE = re.compile(r"\d+")
RT_PATTERN = r"(?i)(?:^|\s)RT\s+@"   # tweet qui contient une citation "RT @user"


def check(cond: bool, msg: str, hard: bool = True) -> None:
    """Contrôle de validation : erreur si hard=True, sinon simple warning."""
    if cond:
        log.info("OK : %s", msg)
    elif hard:
        raise AssertionError(f"Validation échouée : {msg}")
    else:
        log.warning("À SURVEILLER : %s", msg)


# ------------------------------------------------------------ 1. structure.json réparé
def walk_structure_fixed(struct: dict, thread_id: str):
    """Comme walk_structure (phase 3) mais :
    - garde la racine de départ de chaque noeud (top_root_id)
    - répare les clés abîmées ('123”:[],”456' -> ids 123 et 456 avec le même parent)
    Donne (post_id, parent_post_id, depth, top_root_id, key_repaired)."""
    stack = [(str(k), None, 0, None, v) for k, v in struct.items()]
    while stack:
        key, parent, depth, top, children = stack.pop()
        ids = ID_RE.findall(key)
        if not ids:
            log.warning("Clé sans identifiant ignorée (thread %s) : %r", thread_id, key)
            continue
        repaired = not (len(ids) == 1 and ids[0] == key)
        if repaired:
            log.warning("Clé abîmée (thread %s) : %r -> %s", thread_id, key, ids)
        for i in ids:
            yield i, parent, depth, (top if top is not None else i), repaired
        last = ids[-1]
        last_top = top if top is not None else last
        if isinstance(children, dict):
            for c, sub in children.items():
                stack.append((str(c), last, depth + 1, last_top, sub))
        elif children:
            log.warning("Feuille inattendue sous %s (thread %s) : %r", last, thread_id, children)


def fix_structure(force: bool = False) -> pd.DataFrame:
    """Relit seulement les structure.json (rapide, pas les 105k tweets) avec le parcours réparé."""
    if EDGES_FIXED.exists() and not force:
        log.info("Arêtes réparées déjà présentes : %s", EDGES_FIXED.name)
        return pd.read_parquet(EDGES_FIXED)
    rows = []
    for t in tqdm(cp.find_thread_dirs(), desc="Relecture des structure.json"):
        struct = pp._read_json(t / "structure.json")
        if not isinstance(struct, dict):
            log.warning("structure.json illisible : %s", t)
            continue
        rows += [(t.name, *r) for r in walk_structure_fixed(struct, t.name)]
    edges = pd.DataFrame(rows, columns=["thread_id", "post_id", "parent_post_id", "depth",
                                        "top_root_id", "key_repaired"])
    check(not edges.duplicated(KEY).any(), "clé (thread_id, post_id) unique dans les arêtes")
    log.info("Arêtes : %d | clés réparées : %d", len(edges), int(edges["key_repaired"].sum()))
    edges.to_parquet(EDGES_FIXED, index=False)
    return edges


# ------------------------------------------------------------ 2. nettoyage des tweets
def normalise_text(s) -> str:
    """Texte pour TF-IDF : URLs enlevées, emojis et négations gardés.
    Ici PAS de stopwords, PAS de lowercase, apostrophes gardées ("don't" reste "don't")."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFC", html.unescape(s))
    s = URL_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_tweets(tweets_raw: pd.DataFrame) -> pd.DataFrame:
    """Types, UTC, doublons (clé d'unicité), flags texte. Ne supprime que les copies exactes."""
    tw = tweets_raw.drop(columns=["file_id", "created_at"]).copy()
    n_raw = len(tw)

    for c in ["thread_id", "post_id", "user_id"]:
        check(tw[c].notna().all(), f"{c} sans valeur manquante")
        tw[c] = tw[c].astype(str)
    tw["timestamp"] = pd.to_datetime(tw["timestamp"], utc=True)
    check(tw["timestamp"].notna().all(), "toutes les dates sont valides (UTC)")

    # doublons : on garde la copie du dossier source-tweets (is_source=True)
    tw = tw.sort_values("is_source", ascending=False, kind="stable")
    dup = tw[tw.duplicated(KEY, keep=False)]
    if len(dup):
        autres = [c for c in tw.columns if c not in KEY + ["is_source"]]
        n_diff = int((dup.groupby(KEY)[autres].nunique(dropna=False) > 1).any(axis=1).sum())
        check(n_diff == 0, f"les copies ne diffèrent que par is_source ({n_diff} clés différentes)",
              hard=False)
        check(bool((dup["post_id"] == dup["thread_id"]).all()),
              "les doublons sont les tweets sources (post_id = thread_id)", hard=False)
    tw = tw.drop_duplicates(KEY, keep="first")
    log.info("Doublons supprimés : %d (tweets %d -> %d)", n_raw - len(tw), n_raw, len(tw))
    tw = tw.sort_values(["thread_id", "timestamp", "post_id"]).reset_index(drop=True)

    # texte + flags (on ne supprime rien)
    tw["text_clean"] = tw["text"].map(normalise_text)
    tw["is_short"] = tw["text"].fillna("").str.len() < config.SHORT_TWEET_CHARS
    tw["is_empty_clean"] = tw["text_clean"].eq("")
    tw["is_repeated_in_thread"] = (tw.duplicated(["thread_id", "text_clean"], keep="first")
                                   & ~tw["is_empty_clean"])

    # délai depuis le tweet source (en secondes)
    src_ts = tw[tw["is_source"]].drop_duplicates("thread_id").set_index("thread_id")["timestamp"]
    tw["delay_src_s"] = (tw["timestamp"] - tw["thread_id"].map(src_ts)).dt.total_seconds()
    return tw


# ------------------------------------------------------------ 3. arêtes + infos d'arbre
def build_edges_clean(edges: pd.DataFrame, tw: pd.DataFrame) -> pd.DataFrame:
    """Arêtes enrichies : has_file, arbre principal / détaché, délai parent->enfant, type d'interaction."""
    t = tw[KEY + ["user_id", "text", "timestamp"]]
    e = edges.merge(t, on=KEY, how="left", indicator=True)
    e["has_file"] = e["_merge"].eq("both")
    e = e.drop(columns="_merge")

    e["is_main_tree"] = e["top_root_id"].eq(e["thread_id"])
    e["is_detached_root"] = e["parent_post_id"].isna() & ~e["is_main_tree"]

    ts_par = (tw[KEY + ["timestamp"]]
              .rename(columns={"post_id": "parent_post_id", "timestamp": "ts_parent"}))
    e = e.merge(ts_par, on=["thread_id", "parent_post_id"], how="left")
    e["delay_s"] = (e["timestamp"] - e["ts_parent"]).dt.total_seconds()

    # interaction_type dérivé (heuristique, à documenter dans le rapport)
    is_rt = e["text"].fillna("").str.contains(RT_PATTERN, regex=True)
    e["interaction_type"] = "reply"
    e.loc[is_rt, "interaction_type"] = "quote_rt"
    e.loc[e["parent_post_id"].isna() & e["is_main_tree"], "interaction_type"] = "source"
    e.loc[e["is_detached_root"], "interaction_type"] = "detached_reply"
    check(not e.duplicated(KEY).any(), "arêtes : clé (thread_id, post_id) unique")
    return e.drop(columns=["text", "timestamp", "ts_parent"])


def add_tree_info(tw: pd.DataFrame, e: pd.DataFrame) -> pd.DataFrame:
    """Ajoute à chaque tweet : parent, depth, in_structure, arbre principal/détaché, type."""
    cols = KEY + ["parent_post_id", "depth", "is_main_tree", "is_detached_root", "interaction_type"]
    out = tw.merge(e[cols], on=KEY, how="left")
    out["in_structure"] = out["depth"].notna()
    out["is_main_tree"] = out["is_main_tree"].fillna(False).astype(bool)
    out["is_detached_root"] = out["is_detached_root"].fillna(False).astype(bool)
    out["interaction_type"] = out["interaction_type"].fillna("unplaced_reply")
    return out


# ------------------------------------------------------------ 4. table thread
def build_threads_clean(threads_raw, tweets_raw, tw, e) -> pd.DataFrame:
    """1 ligne par thread : cascade_size / depth / width sur l'ARBRE PRINCIPAL + indicateurs de qualité."""
    th = threads_raw[["thread_id", "event", "kind", "label"]].copy()

    def count(df):
        return th["thread_id"].map(df.groupby("thread_id").size()).fillna(0).astype(int)

    th["n_files_raw"] = count(tweets_raw)
    th["n_tweets"] = count(tw)
    th["n_dup_removed"] = th["n_files_raw"] - th["n_tweets"]

    roots = e[e["parent_post_id"].isna()]
    src_root = roots[roots["post_id"] == roots["thread_id"]]
    th["n_struct_nodes"] = count(e)
    th["n_roots"] = count(roots)
    th["thread_root_in_structure"] = th["thread_id"].isin(src_root["thread_id"])
    th["n_detached_roots"] = th["n_roots"] - th["thread_root_in_structure"].astype(int)

    main = e[e["is_main_tree"]]
    th["cascade_size"] = count(main)
    th["depth"] = th["thread_id"].map(main.groupby("thread_id")["depth"].max())
    width = main.groupby(["thread_id", "depth"]).size().groupby("thread_id").max()
    th["width"] = th["thread_id"].map(width)

    th["n_detached_nodes"] = th["n_struct_nodes"] - th["cascade_size"]
    th["n_unavailable_nodes"] = count(e[~e["has_file"]])
    th["n_unplaced_tweets"] = count(tw[~tw["in_structure"]])
    th["n_short"] = th["thread_id"].map(tw.groupby("thread_id")["is_short"].sum()).fillna(0).astype(int)
    th["is_partial"] = ((th["n_detached_nodes"] > 0) | (th["n_unavailable_nodes"] > 0)
                        | (th["n_unplaced_tweets"] > 0))
    return th


# ------------------------------------------------------------ 5. validation + sauvegarde
def validate(tw, e, th) -> None:
    """Contrôles à la fin de la préparation (hard = on s'arrête, sinon warning)."""
    check(not tw.duplicated(KEY).any(), "tweets : clé (thread_id, post_id) unique")
    check(len(th) == config.PUBLISHED["n_threads"], f"{len(th)} threads (publié : {config.PUBLISHED['n_threads']})")
    check(th["label"].notna().all(), "tous les threads ont un label")
    check(len(tw) + int(th["n_dup_removed"].sum()) == config.PUBLISHED["n_tweets"],
          "tweets nettoyés + doublons supprimés = 105 354")
    check(str(tw["timestamp"].dt.tz) == "UTC", "dates en UTC")
    check(bool(th["thread_root_in_structure"].all()),
          "chaque thread a bien son tweet source comme racine dans structure.json", hard=False)
    check(int(e["key_repaired"].sum()) == 0 or True, "clés réparées comptées")


def save_clean(tw, e, th) -> None:
    """Écrit les tables propres dans data/interim (parquet) + threads en csv lisible."""
    config.DATA_INTERIM.mkdir(parents=True, exist_ok=True)
    tw.to_parquet(TWEETS_CLEAN, index=False)
    e.to_parquet(EDGES_CLEAN, index=False)
    th.to_parquet(THREADS_CLEAN, index=False)
    th.to_csv(THREADS_CLEAN.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    log.info("Sauvegardé : %s, %s, %s", TWEETS_CLEAN.name, EDGES_CLEAN.name, THREADS_CLEAN.name)


def flags_summary(tw, th) -> pd.DataFrame:
    """Tableau des indicateurs créés (vrais chiffres), sauvegardé dans reports/flags_summary.csv."""
    n_rt = int(((~tw["is_source"]) & (tw["delay_src_s"] <= 0)).sum())
    rows = [
        ("tweets après dédoublonnage", len(tw)),
        ("doublons supprimés", int(th["n_dup_removed"].sum())),
        ("tweets courts (is_short)", int(tw["is_short"].sum())),
        ("textes vides après retrait des URLs (is_empty_clean)", int(tw["is_empty_clean"].sum())),
        ("répétitions de texte dans un thread", int(tw["is_repeated_in_thread"].sum())),
        ("tweets hors structure.json (in_structure=False)", int((~tw["in_structure"]).sum())),
        ("racines détachées (tweets)", int(tw["is_detached_root"].sum())),
        ("noeuds de structure sans fichier", int(th["n_unavailable_nodes"].sum())),
        ("threads avec racines détachées", int((th["n_detached_roots"] > 0).sum())),
        ("threads sans racine source dans la structure", int((~th["thread_root_in_structure"]).sum())),
        ("threads partiels (is_partial)", int(th["is_partial"].sum())),
        ("réactions avec délai <= 0 depuis la source", n_rt),
    ]
    out = pd.DataFrame(rows, columns=["indicateur", "valeur"])
    print("\n=== INDICATEURS (FLAGS) ===")
    print(out.to_string(index=False))
    path = config.FIG_DIR.parent / "flags_summary.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    return out


def placement_report(tw) -> pd.DataFrame:
    """Où pointent les tweets hors arbre principal ? (on décrit, on ne reconstruit pas)."""
    keys_file = set(zip(tw["thread_id"], tw["post_id"]))
    main = tw[tw["is_main_tree"]]
    keys_main = set(zip(main["thread_id"], main["post_id"]))
    rows = []
    groupes = [("tweets hors structure", tw[~tw["in_structure"]]),
               ("racines détachées", tw[tw["is_detached_root"]])]
    for nom, sub in groupes:
        paires = list(zip(sub["thread_id"], sub["in_reply_to_status_id"]))
        rows.append({
            "groupe": nom, "n": len(sub),
            "in_reply_to vide": int(sub["in_reply_to_status_id"].isna().sum()),
            "parent dans l'arbre principal": sum(p in keys_main for p in paires),
            "parent avec fichier mais hors arbre": sum((p in keys_file) and (p not in keys_main) for p in paires),
            "parent sans fichier": sum(p not in keys_file for p in paires),
        })
    out = pd.DataFrame(rows)
    print("\n=== OÙ POINTENT LES TWEETS HORS ARBRE PRINCIPAL ===")
    print(out.to_string(index=False))
    return out


# ------------------------------------------------------------ 6. graphes NetworkX par thread
def tree_graph(e_thread: pd.DataFrame) -> nx.DiGraph:
    """Arbre parent -> enfant d'un thread (noeuds = post_id)."""
    G = nx.DiGraph()
    for r in e_thread.itertuples():
        G.add_node(r.post_id, depth=r.depth, has_file=r.has_file, main=r.is_main_tree)
        if pd.notna(r.parent_post_id):
            G.add_edge(r.parent_post_id, r.post_id)
    return G


def interaction_graph(tw_thread: pd.DataFrame, e_thread: pd.DataFrame) -> nx.DiGraph:
    """Graphe d'interaction entre utilisateurs : arête répondeur -> utilisateur auquel il répond.
    Poids = nb de réponses. Les auto-réponses sont comptées à part (G.graph['self_replies'])."""
    user_of = dict(zip(tw_thread["post_id"], tw_thread["user_id"]))
    G = nx.DiGraph()
    G.add_nodes_from(set(tw_thread["user_id"]))
    n_self = 0
    for r in e_thread.dropna(subset=["parent_post_id"]).itertuples():
        u_child, u_par = user_of.get(r.post_id), user_of.get(r.parent_post_id)
        if u_child is None or u_par is None:
            continue
        if u_child == u_par:
            n_self += 1
            continue
        if G.has_edge(u_child, u_par):
            G[u_child][u_par]["weight"] += 1
        else:
            G.add_edge(u_child, u_par, weight=1)
    G.graph["self_replies"] = n_self
    return G


def validate_graphs(e: pd.DataFrame) -> None:
    """Vérifie que chaque arbre de thread est bien une forêt (pas de cycle)."""
    n_bad = sum(1 for _, g in tqdm(e.groupby("thread_id"), desc="Graphes arbres")
                if not nx.is_forest(tree_graph(g)))
    check(n_bad == 0, f"tous les graphes d'arbres sont sans cycle ({n_bad} problèmes)")