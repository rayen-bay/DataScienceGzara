# %% [markdown]
# # Phase 3 : Compréhension des données (EDA + audit qualité)
# On lit le raw (jamais modifié) vers interim, on regarde, on audite. On ne nettoie rien ici.

# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import pheme_parse as pp
from src import eda

set_seed(config.RANDOM_SEED)

# %% [markdown]
# ## 3.1 Lecture brute -> data/interim (la 1ère fois ça prend 1 à 3 min, ensuite c'est en cache)

# %%
tweets, edges, threads = pp.build_raw_tables()      # force=True pour tout refaire
print("tweets :", tweets.shape, "| arêtes :", edges.shape, "| threads :", threads.shape)
print(tweets.head(3).to_string())

# %% [markdown]
# ## 3.2 Table thread (cascade_size, depth, width calculés depuis structure.json)

# %%
th = eda.build_thread_table(threads, edges)
tw = eda.enrich_tweets(tweets, th)
edges_ts = eda.attach_timestamps(edges, tweets)
eda.print_summary(th)

# %% [markdown]
# ## 3.3 Audit qualité (tableau sauvegardé dans reports/quality_audit.csv)

# %%
audit = eda.quality_audit(tweets, edges, edges_ts, th)

# %% [markdown]
# ## 3.4 Figures (sauvegardées dans reports/figures/)

# %%
eda.fig_label_distribution(th)
eda.fig_cascade_size(th)
eda.fig_depth_boxplot(th)

# %%
eda.fig_activity_by_event(tw)
eda.fig_reaction_delay(tw)
share = eda.fig_rumour_share_by_event(th)