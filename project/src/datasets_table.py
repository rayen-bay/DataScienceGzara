"""Tableau comparatif des 4 datasets étudiés, exporté en CSV.
Les valeurs marquées '(à vérifier)' viennent de ma mémoire de la littérature :
à confirmer avec les articles/pages officielles avant de les citer dans le rapport."""
import pandas as pd

import config


def build_datasets_table() -> pd.DataFrame:
    rows = [
        {"dataset": "PHEME", "source": "Twitter (9 événements)", "référence": "Kochkina et al. 2018",
         "labels": "True / False / Unverified / Non-rumour",
         "contenu_propagation": "arbres de réponses (structure.json)",
         "taille": "6 425 threads, 105 354 tweets", "utilisé_comme": "dataset principal"},
        {"dataset": "FakeNewsNet", "source": "PolitiFact + GossipCop", "référence": "Shu et al. 2018",
         "labels": "Real / Fake", "contenu_propagation": "tweets/retweets liés aux articles",
         "taille": "(à vérifier)", "utilisé_comme": "comparaison (pas de fusion)"},
        {"dataset": "Twitter15/16", "source": "Twitter", "référence": "Ma et al. 2016/2017",
         "labels": "Non-rumor / True / False / Unverified", "contenu_propagation": "arbres de retweets",
         "taille": "(à vérifier)", "utilisé_comme": "comparaison"},
        {"dataset": "Higgs Twitter", "source": "Twitter (annonce du boson de Higgs, juillet 2012)",
         "référence": "De Domenico et al. 2013 / SNAP",
         "labels": "aucun (pas de véracité)", "contenu_propagation": "RT / MT / RE horodatés",
         "taille": "456 626 noeuds, 14,9M arêtes", "utilisé_comme": "pipeline séparé (structure de diffusion)"},
    ]
    return pd.DataFrame(rows)


def export_datasets_table() -> pd.DataFrame:
    df = build_datasets_table()
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out = config.DATA_PROCESSED / "datasets_comparison.csv"
    df.to_csv(out, index=False, encoding="utf-8")
    print(df.to_string(index=False))
    print("Exporté :", out)
    return df