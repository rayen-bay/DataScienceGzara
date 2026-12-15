# %% [markdown]
# # C : split aléatoire vs leave-one-event-out + intervalles de confiance
# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import evaluation

set_seed(config.RANDOM_SEED)

# %%
evaluation.run()