"""Tableau comparatif des datasets étudiés, exporté en CSV.
Tailles : PHEME = notre inventaire (phase 2) ; FakeNewsNet = comptage des 4 CSV du dépôt GitHub (master, 9 déc. 2026) ;
Twitter15/16 = comptage des fichiers label.txt (1 490 et 818 lignes, attribution à confirmer par le dossier d'origine) ;
Higgs = fichier activity téléchargé (phase 2 et annexe)."""
import pandas as pd

import config


def build_datasets_table() -> pd.DataFrame:
    rows = [
        {"dataset": "PHEME", "source": "Twitter (9 événements)", "référence": "Kochkina et al. 2018",
         "labels": "True / False / Unverified / Non-rumour",
         "contenu_propagation": "arbres de réponses (structure.json), texte de tous les tweets",
         "taille": "6 425 threads, 105 354 tweets", "utilisé_comme": "dataset principal"},
        {"dataset": "FakeNewsNet", "source": "PolitiFact + GossipCop", "référence": "Shu et al. 2018",
         "labels": "Real / Fake",
         "contenu_propagation": "ids des tweets partageant l'article (tweets et retweets à télécharger avec l'API Twitter)",
         "taille": "23 196 articles (PolitiFact 1 056, GossipCop 22 140) ; 2 063 442 ids de tweets",
         "utilisé_comme": "comparaison (pas de fusion)"},
        {"dataset": "Twitter15", "source": "Twitter", "référence": "Liu et al. 2015 ; publié par Ma et al. 2017",
         "labels": "Non-rumor / True / False / Unverified",
         "contenu_propagation": "arbres de retweets (uid, id, délai en min) ; texte de la source seulement",
         "taille": "1 490 arbres (370 false, 372 true, 374 unverified, 374 non-rumor)", "utilisé_comme": "comparaison"},
        {"dataset": "Twitter16", "source": "Twitter", "référence": "Ma et al. 2016 ; publié par Ma et al. 2017",
         "labels": "Non-rumor / True / False / Unverified",
         "contenu_propagation": "arbres de retweets (uid, id, délai en min) ; texte de la source seulement",
         "taille": "818 arbres (205 false, 207 true, 201 unverified, 205 non-rumor)", "utilisé_comme": "comparaison"},
        {"dataset": "Higgs Twitter", "source": "Twitter (annonce du boson de Higgs, juillet 2012)",
         "référence": "De Domenico et al. 2013 / SNAP",
         "labels": "aucun (pas de véracité)", "contenu_propagation": "RT / MT / RE horodatés (pas d'id de tweet)",
         "taille": "activity (utilisé) : 563 069 interactions du 1er au 7 juillet 2012 ; graphe social SNAP : "
                   "456 626 noeuds, 14,9 M arêtes (non téléchargé)",
         "utilisé_comme": "pipeline séparé (diffusion par auteur, graphes d'utilisateurs)"},
    ]
    return pd.DataFrame(rows)


def export_datasets_table() -> pd.DataFrame:
    df = build_datasets_table()
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = config.DATA_PROCESSED / "datasets_comparison.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print("Exporté :", out)
    return df