"""Phase 3 : EDA + audit qualité. Figures en français -> reports/figures/.
On n'interprète rien ici : on calcule et on affiche les vrais chiffres."""
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from tqdm import tqdm

import config
from src.utils import get_logger

log = get_logger("eda")
sns.set_theme(style="whitegrid", context="notebook")

PALETTE = {"True": "#2e7d32", "False": "#c62828", "Unverified": "#f9a825", "Non-rumour": "#607d8b"}


def _save(fig, name: str) -> None:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("Figure sauvegardée : %s", path)


# ------------------------------------------------------------ tables de travail
def build_thread_table(threads: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Ajoute cascade_size / depth / width (calculés depuis structure.json).
    cascade_size = nb de noeuds de l'arbre (source incluse) ; depth = profondeur max (source = 0)."""
    stats = pd.DataFrame({
        "cascade_size": edges.groupby("thread_id").size(),
        "depth": edges.groupby("thread_id")["depth"].max(),
        "width": edges.groupby(["thread_id", "depth"]).size().groupby("thread_id").max(),
    }).reset_index()
    th = threads.merge(stats, on="thread_id", how="left")
    th["ecart_fichiers_arbre"] = th["n_files"] - th["cascade_size"]
    return th


def attach_timestamps(edges: pd.DataFrame, tweets: pd.DataFrame) -> pd.DataFrame:
    """Ajoute à chaque arête le timestamp de l'enfant et du parent + le délai en secondes."""
    tsd = tweets.drop_duplicates(["thread_id", "post_id"])[["thread_id", "post_id", "timestamp"]]
    e = edges.merge(tsd.rename(columns={"timestamp": "ts_child"}),
                    on=["thread_id", "post_id"], how="left")
    e = e.merge(tsd.rename(columns={"post_id": "parent_post_id", "timestamp": "ts_parent"}),
                on=["thread_id", "parent_post_id"], how="left")
    e["delay_s"] = (e["ts_child"] - e["ts_parent"]).dt.total_seconds()
    return e


def enrich_tweets(tweets: pd.DataFrame, th: pd.DataFrame) -> pd.DataFrame:
    """Ajoute event/kind/label du thread et le délai (en minutes) depuis le tweet source."""
    tw = tweets.merge(th[["thread_id", "event", "kind", "label"]], on="thread_id", how="left")
    src_ts = tw[tw["is_source"]].drop_duplicates("thread_id").set_index("thread_id")["timestamp"]
    tw["src_ts"] = tw["thread_id"].map(src_ts)
    tw["delay_src_min"] = (tw["timestamp"] - tw["src_ts"]).dt.total_seconds() / 60
    return tw


def print_summary(th: pd.DataFrame) -> None:
    """Résumé chiffré par label (vrais chiffres, rien d'inventé)."""
    cols = ["cascade_size", "depth", "width"]
    out = th.groupby("label")[cols].agg(["count", "median", "mean", "max"]).round(2)
    print("\n=== RÉSUMÉ PAR LABEL (arbres) ===")
    print(out.reindex(config.LABELS).to_string())


# ------------------------------------------------------------ audit qualité
def quality_audit(tweets, edges, edges_ts, th, save: bool = True) -> pd.DataFrame:
    """Tableau de contrôles. OK = 0 problème ; À SURVEILLER = on flaggue en phase 4 ; INFO = constat."""
    rows = []

    def add(controle, valeur, detail="", info=False):
        statut = "INFO" if info else ("OK" if valeur == 0 else "À SURVEILLER")
        rows.append({"controle": controle, "valeur": int(valeur), "statut": statut, "detail": detail})

    # --- structure des arbres
    add("thread_id dupliqués", th["thread_id"].duplicated().sum())
    add("arbres sans racine unique", (th["n_roots"] != 1).sum())
    add("racine différente de l'id du thread", (~th["root_is_thread_id"]).sum(),
        "attendu : la racine = tweet source = nom du dossier")
    add("noeuds répétés dans un même arbre", th["n_dup_nodes"].sum())
    multi = (edges.dropna(subset=["parent_post_id"])
             .groupby(["thread_id", "post_id"])["parent_post_id"].nunique())
    add("noeuds avec plusieurs parents", (multi > 1).sum())

    n_cycles = 0
    for _, g in tqdm(edges.dropna(subset=["parent_post_id"]).groupby("thread_id"), desc="Test des cycles"):
        G = nx.DiGraph(list(zip(g["parent_post_id"], g["post_id"])))
        if not nx.is_directed_acyclic_graph(G):
            n_cycles += 1
    add("arbres avec un cycle (networkx)", n_cycles)

    # --- temps
    neg = edges_ts[edges_ts["delay_s"] < 0]
    add("délais négatifs (réponse avant son parent)", len(neg),
        f"{neg['thread_id'].nunique()} threads concernés, délais mesurables sur {int(edges_ts['delay_s'].notna().sum())} arêtes")
    add("dates manquantes ou non parsées", tweets["timestamp"].isna().sum())

    # --- doublons
    add("lignes tweets exactement dupliquées", tweets.duplicated().sum())
    add("doublons de la clé (thread_id, post_id)", tweets.duplicated(["thread_id", "post_id"]).sum())
    n_multi = int(tweets.groupby("post_id")["thread_id"].nunique().gt(1).sum())
    add("post_id présents dans plusieurs threads", n_multi,
        "d'où la clé d'unicité (thread_id, post_id) en phase 4", info=True)

    # --- valeurs manquantes
    for col in ["text", "user_id", "created_at"]:
        add(f"valeurs manquantes : {col}", tweets[col].isna().sum())
    add("textes vides", (tweets["text"].fillna("").str.strip() == "").sum())
    add("tweets courts (< 20 caractères)", (tweets["text"].fillna("").str.len() < 20).sum(),
        "à flagger, pas supprimer", info=True)

    # --- tweets indisponibles / hors structure
    keys_t = tweets[["thread_id", "post_id"]].drop_duplicates()
    m = edges.merge(keys_t, on=["thread_id", "post_id"], how="left", indicator=True)
    no_file = m[m["_merge"] == "left_only"]
    add("noeuds de structure.json sans fichier tweet (indisponibles)", len(no_file),
        f"{no_file['thread_id'].nunique()} threads concernés (pas de marqueur 'supprimé' dans PHEME, on déduit)")
    m2 = keys_t.merge(edges[["thread_id", "post_id"]].drop_duplicates(),
                      on=["thread_id", "post_id"], how="left", indicator=True)
    no_struct = m2[m2["_merge"] == "left_only"]
    add("fichiers tweet absents de structure.json", len(no_struct),
        f"{no_struct['thread_id'].nunique()} threads concernés")
    add("fichiers json illisibles", th["n_bad_json"].sum())

    # --- cohérence parent (structure) vs in_reply_to (tweet)
    irt = tweets.drop_duplicates(["thread_id", "post_id"])[["thread_id", "post_id", "in_reply_to_status_id"]]
    m3 = edges.dropna(subset=["parent_post_id"]).merge(irt, on=["thread_id", "post_id"], how="inner")
    m3 = m3.dropna(subset=["in_reply_to_status_id"])
    mismatch = (m3["parent_post_id"] != m3["in_reply_to_status_id"]).sum()
    add("parent (structure.json) différent de in_reply_to du tweet", mismatch,
        f"sur {len(m3)} comparaisons possibles", info=True)

    # --- cascades partielles et déséquilibres
    add("threads sans aucune réponse (source seule)", (th["cascade_size"] <= 1).sum(),
        "cascades très courtes, à flagger", info=True)
    ev = th["event"].value_counts()
    add("déséquilibre entre événements (rapport max/min de threads)", ev.max() // ev.min(),
        f"min = {ev.idxmin()} ({ev.min()}), max = {ev.idxmax()} ({ev.max()})", info=True)
    lab = th["label"].value_counts()
    add("déséquilibre entre classes (rapport max/min de threads)", lab.max() // lab.min(),
        f"min = {lab.idxmin()} ({lab.min()}), max = {lab.idxmax()} ({lab.max()})", info=True)

    audit = pd.DataFrame(rows)
    print("\n=== AUDIT QUALITÉ ===")
    print(audit.to_string(index=False))
    if save:
        out = config.FIG_DIR.parent / "quality_audit.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        audit.to_csv(out, index=False, encoding="utf-8-sig")
        log.info("Audit sauvegardé : %s", out)
    return audit


# ------------------------------------------------------------ figures
def fig_label_distribution(th: pd.DataFrame) -> None:
    counts = th["label"].value_counts().reindex(config.LABELS)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette=PALETTE,
                legend=False, ax=ax)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v} ({v / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_title("Répartition des threads par label (PHEME)")
    ax.set_xlabel("Label")
    ax.set_ylabel("Nombre de threads")
    _save(fig, "03_distribution_labels.png")


def fig_cascade_size(th: pd.DataFrame) -> None:
    d = th.dropna(subset=["cascade_size", "label"])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=d, x="cascade_size", hue="label", hue_order=config.LABELS, palette=PALETTE,
                 log_scale=(True, True), element="step", fill=False, bins=30, ax=ax)
    ax.set_title("Taille des cascades (échelles logarithmiques)")
    ax.set_xlabel("Taille de la cascade (nombre de tweets, source incluse)")
    ax.set_ylabel("Nombre de threads")
    _save(fig, "03_taille_cascades.png")


def fig_depth_boxplot(th: pd.DataFrame) -> None:
    d = th.dropna(subset=["depth", "label"])
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=d, x="label", y="depth", order=config.LABELS, hue="label",
                palette=PALETTE, legend=False, ax=ax)
    ax.set_title("Profondeur des arbres de réponses selon le label")
    ax.set_xlabel("Label")
    ax.set_ylabel("Profondeur maximale (source = 0)")
    _save(fig, "03_profondeur_par_label.png")


def fig_activity_by_event(tw: pd.DataFrame, max_hours: int = 72) -> None:
    """Tweets par heure depuis le premier tweet de l'événement (les 72 premières heures)."""
    d = tw.dropna(subset=["timestamp", "event"]).copy()
    t0 = d.groupby("event")["timestamp"].transform("min")
    d["heure"] = ((d["timestamp"] - t0).dt.total_seconds() // 3600).astype(int)
    d = d[d["heure"] <= max_hours]
    counts = d.groupby(["event", "heure"]).size().reset_index(name="n_tweets")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=counts, x="heure", y="n_tweets", hue="event", ax=ax)
    ax.set_yscale("log")
    ax.set_title(f"Activité au cours du temps par événement ({max_hours} premières heures)")
    ax.set_xlabel("Heures depuis le premier tweet de l'événement")
    ax.set_ylabel("Tweets par heure (échelle log)")
    _save(fig, "03_activite_par_evenement.png")


def fig_reaction_delay(tw: pd.DataFrame) -> None:
    """Courbe cumulée du délai des réactions après le tweet source, avec les fenêtres 1/5/15/60 min."""
    r = tw[(~tw["is_source"]) & tw["delay_src_min"].notna() & tw["label"].notna()]
    pos = r[r["delay_src_min"] > 0]
    print(f"Réactions avec délai mesurable : {len(r)} ; gardées (délai > 0) : {len(pos)}")
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.ecdfplot(data=pos, x="delay_src_min", hue="label", hue_order=config.LABELS,
                 palette=PALETTE, log_scale=True, ax=ax)
    for w in config.TIME_WINDOWS_MIN:
        ax.axvline(w, ls="--", lw=0.8, color="gray")
        ax.text(w, 0.02, f"{w} min", rotation=90, va="bottom", ha="right", fontsize=8)
    ax.set_title("Part des réactions reçues en fonction du temps écoulé depuis la source")
    ax.set_xlabel("Délai depuis le tweet source (minutes, échelle log)")
    ax.set_ylabel("Proportion cumulée des réactions")
    _save(fig, "03_delai_reactions.png")


def fig_rumour_share_by_event(th: pd.DataFrame) -> pd.DataFrame:
    g = th.groupby("event").agg(n_threads=("thread_id", "size"),
                                n_rumours=("kind", lambda s: int((s == "rumours").sum())))
    g["part_rumeurs"] = g["n_rumours"] / g["n_threads"]
    g = g.sort_values("part_rumeurs", ascending=False)
    print("\n=== PART DE RUMEURS PAR ÉVÉNEMENT ===")
    print(g.assign(part_rumeurs=(g["part_rumeurs"] * 100).round(1)).to_string())
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=g.reset_index(), y="event", x="part_rumeurs", color="#455a64", ax=ax)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    for i, (share, n) in enumerate(zip(g["part_rumeurs"], g["n_threads"])):
        ax.text(share, i, f" {share:.1%} (sur {n} threads)", va="center", fontsize=9)
    ax.set_title("Part de rumeurs parmi les threads, par événement")
    ax.set_xlabel("Part de rumeurs")
    ax.set_ylabel("Événement")
    _save(fig, "03_part_rumeurs_par_evenement.png")
    return g