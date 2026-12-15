# %% [markdown]
# # Phase 9 : Q1/Q2 (tests par événement), Q3 (influence), anomalies, explication, erreurs
# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import analysis

set_seed(config.RANDOM_SEED)

# %%
analysis.run()