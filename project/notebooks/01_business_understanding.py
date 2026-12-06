# %% [markdown]
# # Phase 1 : Compréhension du problème (CRISP-DM)
#
# ## Définitions
# - **Rumeur** : information non vérifiée au moment où elle circule, dont la
#   véracité reste à établir (elle peut finir vraie, fausse ou rester non vérifiée).
# - **Fake news** : information fausse présentée comme vraie (le côté
#   "intention de tromper" est difficile à prouver avec nos données).
# - Dans PHEME : une rumeur peut donc être True / False / Unverified,
#   et les non-rumeurs sont des tweets qui ne sont pas des rumeurs.
#
# ## Critères de succès (mesurables)
# 1. Les 3 questions d'analyse reçoivent une réponse chiffrée + une figure.
# 2. Le modèle bat le DummyClassifier en macro-F1, évalué en leave-one-event-out.
# 3. Pipeline reproductible : `python run_all.py` régénère tout depuis data/raw.
# 4. Le détecteur d'anomalies sort un score de suspicion, jamais un verdict.
#
# ## Risques et limites
# - Tweets supprimés / indisponibles (arbres incomplets).
# - Accès API Twitter/X fermé : on ne peut pas ré-collecter.
# - Biais du dataset : 9 événements seulement, surtout anglophones.
# - Biais d'annotation : labels posés par des annotateurs humains,
#   certains ont une vérité connue seulement après coup.
# - Déséquilibre entre événements et entre classes.

# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config

print("=== OBJECTIFS ===")
for o in config.OBJECTIVES:
    print("-", o)
print("\n=== QUESTIONS DE RECHERCHE ===")
for q in config.RESEARCH_QUESTIONS:
    print("-", q)
print("\nLabels :", config.LABELS)
print("Fenêtres (min) :", config.TIME_WINDOWS_MIN)
print("Seed :", config.RANDOM_SEED)
print("\n", config.DISCLAIMER)

# %%
# Création des dossiers (au cas où)
for d in [config.DATA_RAW, config.DATA_INTERIM, config.DATA_PROCESSED,
          config.MODELS_DIR, config.FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)
    print("OK :", d)