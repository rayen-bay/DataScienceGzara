# %% diagnostic phase 3 -> 4 : on relit le cache interim (rapide)
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src import pheme_parse as pp

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)
tweets, edges, threads = pp.build_raw_tables()      # relit les parquet
key = ["thread_id", "post_id"]

# %% 1) arbres avec racine anormale
bad = threads[(threads["n_roots"] != 1) | (~threads["root_is_thread_id"])]
print("\n[1] arbres à racine anormale :", len(bad))
print("racine unique mais différente du thread_id :",
      int(((threads["n_roots"] == 1) & (~threads["root_is_thread_id"])).sum()))
print("\nn_roots :\n", bad["n_roots"].value_counts().to_string())
print("\nlabels :\n", bad["label"].value_counts(dropna=False).to_string())
print("\névénements :\n", bad["event"].value_counts().to_string())
print(bad[["thread_id", "event", "label", "n_roots", "n_struct_nodes", "n_files"]]
      .head(5).to_string(index=False))

# %% 2) doublons (thread_id, post_id)
dup = tweets[tweets.duplicated(key, keep=False)].sort_values(key)
print("\n[2] lignes impliquées :", len(dup), "| clés dupliquées :", len(dup.drop_duplicates(key)))
print("copies par clé :\n", dup.groupby(key).size().value_counts().to_string())
print("threads concernés :", dup["thread_id"].nunique())
diff_cols = {c: int((dup.groupby(key)[c].nunique(dropna=False) > 1).sum())
             for c in tweets.columns if c not in key}
print("nb de clés dont la colonne diffère entre copies :", diff_cols)
print("is_source dans les lignes dupliquées :\n", dup["is_source"].value_counts().to_string())

# %% 3) tweets avec fichier mais hors structure.json
keys_struct = edges[key].drop_duplicates()
m = tweets.drop_duplicates(key).merge(keys_struct, on=key, how="left", indicator=True)
orph = m[m["_merge"] == "left_only"].copy()
th = threads.set_index("thread_id")
orph["label"] = orph["thread_id"].map(th["label"])
orph["event"] = orph["thread_id"].map(th["event"])
print("\n[3] tweets hors structure :", len(orph))
print("is_source :\n", orph["is_source"].value_counts().to_string())
print("\npar label :\n", orph["label"].value_counts(dropna=False).to_string())
print("\npar événement :\n", orph["event"].value_counts().to_string())
print("\nnb d'orphelins par thread :\n", orph.groupby("thread_id").size().describe().round(1).to_string())

# leur parent (in_reply_to) est-il dans l'arbre ?
parents = keys_struct.rename(columns={"post_id": "in_reply_to_status_id"}).assign(parent_in_tree=True)
p = orph.drop(columns="_merge").merge(parents, on=["thread_id", "in_reply_to_status_id"], how="left")
print("\nin_reply_to manquant :", int(p["in_reply_to_status_id"].isna().sum()), "/", len(p))
print("parent présent dans l'arbre :", int(p["parent_in_tree"].fillna(False).sum()), "/", len(p))

# %% 4) noeud de structure.json sans fichier
m2 = edges.merge(tweets[key].drop_duplicates(), on=key, how="left", indicator=True)
print("\n[4] noeud(s) sans fichier :")
print(m2[m2["_merge"] == "left_only"].to_string(index=False))