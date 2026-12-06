# %% [markdown]
# # Phase 7 : Modèles, leave-one-event-out
# 4 classes, fenêtres 1/5/15/60 min, baselines Dummy, TF-IDF ajusté dans chaque fold.

# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import models

set_seed(config.RANDOM_SEED)

# %%
# Test rapide : models.run(windows=[15], models=["logreg_num", "rf_num"])
res, per_ev, oof = models.run()