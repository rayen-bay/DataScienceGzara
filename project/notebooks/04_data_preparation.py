# %% [markdown]
# # Phase 4 : Préparation des données
# raw (jamais touché) -> interim (nettoyé + flags). Le dossier processed sera rempli en phase 5.
# Principe : on crée des indicateurs au lieu de supprimer (sauf les copies du même tweet).

# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import config
from src.utils import set_seed
from src import pheme_parse as pp
from src import prepare as pr

set_seed(config.RANDOM_SEED)

# %% [markdown]
# ## 4.1 Relecture du cache interim + réparation de structure.json (rapide)

# %%
tweets_raw, edges_raw, threads_raw = pp.build_raw_tables()   # cache de la phase 3
edges = pr.fix_structure()                                    # structure.json réparé

# %% [markdown]
# ## 4.2 Nettoyage, flags, arêtes, table thread

# %%
tw = pr.clean_tweets(tweets_raw)
e = pr.build_edges_clean(edges, tw)
tw = pr.add_tree_info(tw, e)
th = pr.build_threads_clean(threads_raw, tweets_raw, tw, e)

# %% [markdown]
# ## 4.3 Validation + sauvegarde (interim)

# %%
pr.validate(tw, e, th)
pr.save_clean(tw, e, th)

# %% [markdown]
# ## 4.4 Indicateurs créés et placement des tweets hors arbre principal

# %%
pr.flags_summary(tw, th)
pr.placement_report(tw)

# %% [markdown]
# ## 4.5 Graphes NetworkX par thread (arbre + interaction entre utilisateurs)

# %%
pr.validate_graphs(e)

tid = th.sort_values("cascade_size", ascending=False).iloc[0]["thread_id"]
G_tree = pr.tree_graph(e[e["thread_id"] == tid])
G_int = pr.interaction_graph(tw[tw["thread_id"] == tid], e[e["thread_id"] == tid])
print(f"\nThread le plus gros : {tid}")
print("arbre :", G_tree.number_of_nodes(), "noeuds,", G_tree.number_of_edges(), "arêtes")
print("interaction :", G_int.number_of_nodes(), "utilisateurs,", G_int.number_of_edges(),
      "arêtes, auto-réponses :", G_int.graph["self_replies"])