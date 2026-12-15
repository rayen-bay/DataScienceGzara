"""Loader SNAP Higgs Twitter (juillet 2012). PIPELINE SÉPARÉ de PHEME.

- Pas de labels de véracité.
- IDs d'utilisateurs différents de ceux de PHEME : on ne fusionne JAMAIS les deux.
Fichiers : social_network (suivi), retweet/reply/mention_network (pondérés),
activity_time (userA userB timestamp interaction  avec interaction in {RT, MT, RE}).
"""
from pathlib import Path

import pandas as pd

import config
from src.collect_pheme import download_file
from src.utils import get_logger

log = get_logger("higgs")

EXPECTED = {"n_nodes": 456626, "n_edges": 14855842}  # chiffres annoncés par SNAP


def download_higgs(which=("activity", "retweet")) -> None:
    """Télécharge seulement les fichiers demandés (social_network est gros : ~14.9M arêtes)."""
    config.HIGGS_DIR.mkdir(parents=True, exist_ok=True)
    for key in which:
        url = config.HIGGS_URLS[key]
        try:
            download_file(url, config.HIGGS_DIR / url.split("/")[-1])
        except Exception as e:
            log.error("Échec %s : %s\n    -> téléchargement manuel depuis %s", key, e, url)


def _path(name: str) -> Path:
    p = config.HIGGS_DIR / name
    if not p.exists():
        raise FileNotFoundError(f"{p} introuvable. Lance download_higgs() ou télécharge à la main.")
    return p


def load_activity() -> pd.DataFrame:
    """Charge higgs-activity_time : colonnes src, dst, timestamp, interaction (RT/MT/RE)."""
    df = pd.read_csv(_path("higgs-activity_time.txt.gz"), sep=" ", header=None,
                     names=["src", "dst", "ts", "interaction"])
    assert set(df["interaction"].unique()) <= {"RT", "MT", "RE"}, \
        f"Types d'interaction inattendus : {df['interaction'].unique()}"
    df["timestamp"] = pd.to_datetime(df["ts"], unit="s", utc=True)
    log.info("activity : %d lignes, du %s au %s", len(df), df["timestamp"].min(), df["timestamp"].max())
    return df


def load_edgelist(name: str, weighted: bool = False) -> pd.DataFrame:
    """Charge un edgelist (social / retweet / reply / mention)."""
    cols = ["src", "dst", "weight"] if weighted else ["src", "dst"]
    return pd.read_csv(_path(f"higgs-{name}_network.edgelist.gz"), sep=" ", header=None, names=cols)


def higgs_summary() -> None:
    """Résumé rapide + comparaison avec les chiffres SNAP (si le graphe social est là)."""
    act = load_activity()
    print(act["interaction"].value_counts().to_string())
    print("Utilisateurs distincts dans activity :", pd.concat([act["src"], act["dst"]]).nunique())
    try:
        soc = load_edgelist("social")
        nodes = pd.concat([soc["src"], soc["dst"]]).nunique()
        print(f"Graphe social : {nodes} noeuds (SNAP: {EXPECTED['n_nodes']}), "
              f"{len(soc)} arêtes (SNAP: {EXPECTED['n_edges']})")
    except FileNotFoundError:
        log.warning("Graphe social non téléchargé (optionnel, gros fichier).")