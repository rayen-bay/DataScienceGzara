# %% [markdown]
# # B1 : métadonnées d'utilisateur (JSON bruts) -> features -> expérience tâches A et B
# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import features_user, user_exp

set_seed(config.RANDOM_SEED)

# %% [markdown]
# ## Lecture des JSON (long la première fois, ensuite en cache) + features
# %%
features_user.run()

# %% [markdown]
# ## Expérience (leave-one-event-out, seuil nested, comme la phase 8)
# %%
user_exp.run()