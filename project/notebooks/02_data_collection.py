# %% [markdown]
# # Phase 2 : Collecte des données
# PHEME = principal. Higgs = pipeline séparé (aucune fusion).

# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import collect_pheme as cp
from src import higgs_loader as hg
from src import datasets_table as dt

set_seed(config.RANDOM_SEED)
for d in [config.DATA_RAW, config.DATA_INTERIM, config.DATA_PROCESSED]:
    d.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 2.1 Téléchargement + extraction PHEME
# (si ça échoue, le script affiche la marche à suivre pour le téléchargement manuel)

# %%
if not config.PHEME_DIR.exists() or not any(config.PHEME_DIR.rglob("structure.json")):
    cp.download_pheme()
    cp.extract_archives()
else:
    print("PHEME déjà extrait :", config.PHEME_DIR)

# %% [markdown]
# ## 2.2 Inspection du VRAI schéma (avant d'écrire la suite du pipeline)

# %%
cp.inspect_schema(n_samples=3)

# %% [markdown]
# ## 2.3 Inventaire vs chiffres publiés

# %%
inventory = cp.run_inventory()
inventory.head()

# %% [markdown]
# ## 2.4 Higgs (SNAP), pipeline séparé
# On prend activity + retweet (légers). Le graphe social est optionnel.

# %%
hg.download_higgs(which=("activity", "retweet"))
hg.higgs_summary()

# %% [markdown]
# ## 2.5 Tableau comparatif des datasets

# %%
dt.export_datasets_table()