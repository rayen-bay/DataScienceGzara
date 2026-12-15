# %% [markdown]
# # Phase 8 bis : sous-apprentissage, déséquilibre, sélection de variables, ensembles, réglage
# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import improve

set_seed(config.RANDOM_SEED)

# %%
# Test rapide (quelques minutes) : improve.run(groups=("diag", "imb"), tasks=("A",))
improve.run()