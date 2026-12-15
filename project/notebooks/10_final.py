# %% [markdown]
# # Phase 10 : modèle final, scores pour l'app, résumé des résultats
# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import final

set_seed(config.RANDOM_SEED)

# %%
final.run()