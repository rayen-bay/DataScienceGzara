"""Téléchargement, extraction et inventaire de PHEME (figshare 6392078).

Structure attendue (à CONFIRMER, on ne la suppose pas aveuglément) :
  <event>-all-rnr-threads/{rumours,non-rumours}/<thread_id>/
      source-tweet(s)/<id>.json
      reactions/<id>.json
      annotation.json
      structure.json
Le nom du dossier source peut varier ("source-tweet" ou "source-tweets"),
donc on gère les deux et on affiche un warning si c'est inattendu.
"""
import json
import shutil
import tarfile
import zipfile
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

import config
from src.utils import get_logger

log = get_logger("collect_pheme")

SOURCE_DIR_NAMES = ("source-tweet", "source-tweets")


# ---------------------------------------------------------------- téléchargement
def download_file(url: str, dest: Path, chunk: int = 1 << 20) -> Path:
    """Télécharge un fichier avec barre de progression (ne ré-télécharge pas si déjà là)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log.info("Déjà présent, on saute : %s", dest.name)
        return dest
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True,
                                         desc=dest.name) as bar:
            for part in r.iter_content(chunk):
                f.write(part)
                bar.update(len(part))
    return dest


def manual_download_message() -> str:
    return (
        "\n[!] Téléchargement automatique impossible.\n"
        f"    1. Va sur https://figshare.com/articles/dataset/{config.FIGSHARE_ARTICLE_ID}\n"
        "       (PHEME dataset for Rumour Detection and Veracity Classification)\n"
        f"    2. Télécharge l'archive et mets-la dans : {config.DATA_RAW}\n"
        "    3. Relance ce script (il extraira l'archive tout seul).\n"
    )


def download_pheme() -> list[Path]:
    """Récupère la liste des fichiers via l'API figshare puis les télécharge dans data/raw."""
    try:
        r = requests.get(config.FIGSHARE_API_URL, timeout=30)
        r.raise_for_status()
        files = r.json().get("files", [])
        if not files:
            raise RuntimeError("Aucun fichier listé par l'API figshare")
        log.info("Fichiers figshare : %s", [f["name"] for f in files])
        paths = []
        for f in files:
            paths.append(download_file(f["download_url"], config.DATA_RAW / f["name"]))
        return paths
    except Exception as e:  # réseau, API, etc.
        log.error("Échec du téléchargement : %s", e)
        print(manual_download_message())
        return []


# ---------------------------------------------------------------- extraction
def extract_archives(raw_dir: Path = config.DATA_RAW, out_dir: Path = config.PHEME_DIR) -> None:
    """Extrait tous les .zip / .tar.* trouvés dans data/raw vers data/raw/pheme (récursif)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    archives = [p for p in raw_dir.glob("*")
                if p.is_file() and (p.suffix in {".zip", ".bz2", ".gz", ".tgz", ".tar"})
                and "higgs" not in p.name.lower()]
    if not archives:
        log.warning("Aucune archive PHEME trouvée dans %s", raw_dir)
        return
    for arc in archives:
        log.info("Extraction de %s ...", arc.name)
        try:
            if zipfile.is_zipfile(arc):
                with zipfile.ZipFile(arc) as z:
                    z.extractall(out_dir)
            elif tarfile.is_tarfile(arc):
                with tarfile.open(arc) as t:
                    t.extractall(out_dir)
            else:
                log.warning("Format non reconnu, ignoré : %s", arc.name)
        except Exception as e:
            log.error("Extraction échouée pour %s : %s", arc.name, e)
    # des archives imbriquées sont possibles (zip dans zip)
    for inner in list(out_dir.rglob("*.zip")) + list(out_dir.rglob("*.tar.bz2")):
        target = inner.parent / inner.stem
        if not target.exists():
            log.info("Archive imbriquée : %s", inner.name)
            try:
                if zipfile.is_zipfile(inner):
                    with zipfile.ZipFile(inner) as z:
                        z.extractall(target)
                elif tarfile.is_tarfile(inner):
                    with tarfile.open(inner) as t:
                        t.extractall(target)
            except Exception as e:
                log.error("Échec archive imbriquée %s : %s", inner.name, e)


# ---------------------------------------------------------------- inspection schéma
def find_thread_dirs(root: Path = config.PHEME_DIR) -> list[Path]:
    """Un dossier de thread = contient annotation.json ET structure.json."""
    if not root.exists():
        raise FileNotFoundError(f"{root} n'existe pas. Lance d'abord le téléchargement/extraction.")
    threads = sorted({p.parent for p in root.rglob("structure.json")
                      if (p.parent / "annotation.json").exists()})
    if not threads:
        raise FileNotFoundError(
            f"Aucun thread (annotation.json + structure.json) trouvé sous {root}. "
            "Vérifie l'extraction ou la structure de l'archive.")
    return threads


def get_source_dir(thread: Path) -> Path | None:
    for name in SOURCE_DIR_NAMES:
        if (thread / name).is_dir():
            return thread / name
    return None


def infer_event_and_kind(thread: Path) -> tuple[str, str]:
    """Déduit (event, rumours|non-rumours) depuis le chemin. Warning si inattendu."""
    parts = thread.parts
    kind = "unknown"
    for k in ("non-rumours", "rumours"):
        if k in parts:
            kind = k
            break
    event = "unknown"
    for p in parts:
        if p.endswith("-all-rnr-threads"):   # ex: charliehebdo-all-rnr-threads
            event = p[: -len("-all-rnr-threads")]
            break
    if event == "unknown" or kind == "unknown":
        log.warning("Chemin inattendu, event/kind non déduits : %s", thread)
    return event, kind


def inspect_schema(n_samples: int = 2) -> None:
    """Affiche la VRAIE structure des JSON : n exemples de rumeurs ET de non-rumeurs."""
    threads = find_thread_dirs()
    log.info("%d threads trouvés.", len(threads))
    rum = [t for t in threads if infer_event_and_kind(t)[1] == "rumours"][:n_samples]
    non = [t for t in threads if infer_event_and_kind(t)[1] == "non-rumours"][:n_samples]
    for t in rum + non:
        print("\n" + "=" * 70)
        print("Thread :", t)
        print("Contenu :", sorted(p.name for p in t.iterdir() if not p.name.startswith("._")))
        ann = json.loads((t / "annotation.json").read_text(encoding="utf-8"))
        print("annotation.json :", json.dumps(ann, ensure_ascii=False)[:500])
        st = json.loads((t / "structure.json").read_text(encoding="utf-8"))
        print("structure.json (début) :", json.dumps(st, ensure_ascii=False)[:200])
        src = get_source_dir(t)
        if src is None:
            log.warning("Pas de dossier source-tweet(s) dans %s", t)
            continue
        files = json_files(src)
        if not files:
            log.warning("Aucun json valide dans %s", src)
            continue
        tw = json.loads(files[0].read_text(encoding="utf-8"))
        print("Clés du source tweet :", sorted(tw.keys()))
        for k in ("id_str", "created_at", "text", "user"):
            if k not in tw:
                log.warning("Champ attendu absent du tweet : %s", k)


# ---------------------------------------------------------------- labels
def _norm(v) -> str:
    """Normalise une valeur d'annotation : absent/None -> '', 0 et '0' -> '0', etc."""
    return "" if v is None else str(v).strip()


def derive_label(annotation: dict, kind: str) -> str | None:
    """Label 4 classes depuis annotation.json (confirmé sur les vraies données).

    - non-rumours -> Non-rumour
    - misinformation=1 -> False ; true=1 -> True
    - les deux à 0, ou 'true' absent avec misinformation=0 -> Unverified
    Cas incohérent ou inconnu -> None (on n'invente pas de label).
    """
    if kind == "non-rumours":
        return config.LABEL_NONRUMOUR
    mis = _norm(annotation.get("misinformation"))
    tru = _norm(annotation.get("true"))
    if mis == "1" and tru == "1":
        return None            # incohérent, ne devrait pas arriver
    if mis == "1":
        return config.LABEL_FALSE
    if tru == "1":
        return config.LABEL_TRUE
    if mis in ("", "0") and tru in ("", "0") and not (mis == "" and tru == ""):
        return config.LABEL_UNVERIFIED
    return None


# ---------------------------------------------------------------- inventaire
def count_tweets_in_thread(thread: Path) -> int:
    """Compte les tweets (source + reactions) en ignorant les fichiers '._'."""
    n = 0
    src = get_source_dir(thread)
    if src:
        n += len(json_files(src))
    if (thread / "reactions").is_dir():
        n += len(json_files(thread / "reactions"))
    return n


def build_inventory() -> pd.DataFrame:
    """Une ligne par thread : event, kind, label, nb tweets. Sert à l'inventaire global."""
    rows = []
    n_unlabeled = 0
    for t in tqdm(find_thread_dirs(), desc="Inventaire des threads"):
        event, kind = infer_event_and_kind(t)
        try:
            ann = json.loads((t / "annotation.json").read_text(encoding="utf-8"))
        except Exception as e:
            log.warning("annotation illisible %s : %s", t, e)
            ann = {}
        label = derive_label(ann, kind)
        if label is None:
            n_unlabeled += 1
        rows.append({"thread_id": t.name, "event": event, "kind": kind,
                     "label": label, "n_tweets": count_tweets_in_thread(t)})
    if n_unlabeled:
        log.warning("%d threads sans label déductible (champs annotation inattendus)", n_unlabeled)
    return pd.DataFrame(rows)


def compare_with_published(inv: pd.DataFrame) -> pd.DataFrame:
    """Compare l'inventaire observé aux chiffres publiés et affiche les écarts."""
    pub = config.PUBLISHED
    observed = {
        "n_events": inv["event"].nunique(),
        "n_threads": len(inv),
        "n_tweets": int(inv["n_tweets"].sum()),
        "n_rumours": int((inv["kind"] == "rumours").sum()),
        "True": int((inv["label"] == config.LABEL_TRUE).sum()),
        "False": int((inv["label"] == config.LABEL_FALSE).sum()),
        "Unverified": int((inv["label"] == config.LABEL_UNVERIFIED).sum()),
        "Non-rumour": int((inv["label"] == config.LABEL_NONRUMOUR).sum()),
    }
    rows = [{"indicateur": k, "publié": pub[k], "observé": observed[k],
             "écart": observed[k] - pub[k]} for k in pub]
    cmp_df = pd.DataFrame(rows)
    print("\n=== INVENTAIRE vs CHIFFRES PUBLIÉS ===")
    print(cmp_df.to_string(index=False))
    if (cmp_df["écart"] != 0).any():
        log.warning("Des écarts existent : version du dataset différente ? tweets manquants ? "
                    "règle de label à revoir ? (on n'ignore pas, on investigue en phase 3)")
    return cmp_df


def run_inventory(save: bool = True) -> pd.DataFrame:
    inv = build_inventory()
    print("\nThreads par événement :\n", inv["event"].value_counts().to_string())
    print("\nThreads par label :\n", inv["label"].value_counts(dropna=False).to_string())
    cmp_df = compare_with_published(inv)
    if save:
        config.DATA_INTERIM.mkdir(parents=True, exist_ok=True)
        inv.to_csv(config.DATA_INTERIM / "pheme_inventory.csv", index=False)
        cmp_df.to_csv(config.DATA_INTERIM / "pheme_inventory_vs_published.csv", index=False)
    return inv

def json_files(folder: Path) -> list[Path]:
    """Liste les .json d'un dossier en ignorant les fichiers parasites macOS ('._xxx.json')."""
    return sorted(p for p in folder.glob("*.json") if not p.name.startswith("._"))