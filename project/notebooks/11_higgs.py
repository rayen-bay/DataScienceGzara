# %% [markdown]
# # Annexe A1 : Higgs Twitter, diffusion par auteur (pipeline séparé de PHEME)
# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import higgs_loader as hg
from src import higgs_analysis

set_seed(config.RANDOM_SEED)

# %%
if not (config.HIGGS_DIR / "higgs-activity_time.txt.gz").exists():
    hg.download_higgs(which=("activity",))

# %%
higgs_analysis.run()