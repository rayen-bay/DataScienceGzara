# %% [markdown]
# # Phase 6 : Features sans fuite (fenêtres 1 / 5 / 15 / 60 min)
# Seuls les tweets publiés dans les W premières minutes après la source sont utilisés.

# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import features

set_seed(config.RANDOM_SEED)

# %%
feats, texts = features.run()

# %%
feats.describe().T.head(40)