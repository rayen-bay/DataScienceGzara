# %% [markdown]
# # Phase 8 : sous-tâches, source seule vs source+réponses, seuil nested
# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import tasks

set_seed(config.RANDOM_SEED)

# %%
res, per_ev = tasks.run()