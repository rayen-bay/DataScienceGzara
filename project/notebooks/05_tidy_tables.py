# %% [markdown]
# # Phase 5 : Tables finales (processed)
# interim -> processed : tweets, edges, threads + dictionnaire de données.

# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import tidy

set_seed(config.RANDOM_SEED)

# %%
tw, e, th = tidy.run()

# %%
th.describe(include="all").T.head(30)