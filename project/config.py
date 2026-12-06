"""Configuration centrale du projet (tout est piloté d'ici)."""
from pathlib import Path

# --- Chemins ---
ROOT = Path(__file__).resolve().parent
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

PHEME_DIR = DATA_RAW / "pheme"      # dossier d'extraction de PHEME
HIGGS_DIR = DATA_RAW / "higgs"      # dossier Higgs (SNAP), pipeline séparé

# --- Reproductibilité ---
RANDOM_SEED = 42

# --- Sources de données ---
FIGSHARE_ARTICLE_ID = 6392078
FIGSHARE_API_URL = f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}"
HIGGS_URLS = {
    "social": "https://snap.stanford.edu/data/higgs-social_network.edgelist.gz",
    "retweet": "https://snap.stanford.edu/data/higgs-retweet_network.edgelist.gz",
    "reply": "https://snap.stanford.edu/data/higgs-reply_network.edgelist.gz",
    "mention": "https://snap.stanford.edu/data/higgs-mention_network.edgelist.gz",
    "activity": "https://snap.stanford.edu/data/higgs-activity_time.txt.gz",
}

# --- Labels (4 classes, PAS de binarisation Fake/Real) ---
LABEL_TRUE = "True"
LABEL_FALSE = "False"
LABEL_UNVERIFIED = "Unverified"
LABEL_NONRUMOUR = "Non-rumour"
LABELS = [LABEL_TRUE, LABEL_FALSE, LABEL_UNVERIFIED, LABEL_NONRUMOUR]

# --- Fenêtres temporelles d'observation (minutes) ---
TIME_WINDOWS_MIN = [1, 5, 15, 60]

# --- Chiffres publiés (Kochkina et al. 2018) pour comparer à l'inventaire ---
PUBLISHED = {
    "n_events": 9,
    "n_threads": 6425,
    "n_tweets": 105354,
    "n_rumours": 2402,
    "True": 1067,
    "False": 638,
    "Unverified": 697,
    "Non-rumour": 4023,
}

# --- Objectifs et questions de recherche ---
OBJECTIVES = [
    "Comprendre comment rumeurs et fake news se propagent (cascades).",
    "Comparer cascades vraies vs fausses (taille, profondeur, vitesse initiale).",
    "Identifier les utilisateurs influents (degré, PageRank, intermédiarité).",
    "Utiliser classification + détection d'anomalies comme OUTILS d'appui "
    "(le système signale, l'humain vérifie).",
]
RESEARCH_QUESTIONS = [
    "Q1: Les cascades vraies et fausses diffèrent-elles en taille, profondeur, vitesse initiale ?",
    "Q2: Existe-t-il un lien entre profondeur de cascade et véracité ?",
    "Q3: Quels utilisateurs sont influents (degré, PageRank, betweenness) ?",
]

DISCLAIMER = "Signal, pas verdict : une vérification humaine reste nécessaire."


# --- Phase 4 ---
SHORT_TWEET_CHARS = 20   # en dessous : flag is_short (on ne supprime pas)

# --- Phase 6 ---
FEATURES_PATH = DATA_PROCESSED / "features.parquet"
TEXTS_PATH = DATA_PROCESSED / "thread_texts.parquet"