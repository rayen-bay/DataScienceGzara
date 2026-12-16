# %% [markdown]
# # Embeddings pré-entraînés sur le tweet source (tâches A et B, leave-one-event-out)
# Le modèle d'embeddings est figé (rien n'est appris sur PHEME), donc pas de fuite.
# %%
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src import final, improve
from src import models as M
from src.utils import set_seed

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # multilingue
set_seed(config.RANDOM_SEED)

# %%
df = M.load_data().reset_index(drop=True)
num = [c for c in df.columns if c.startswith("src_")]
E = SentenceTransformer(MODEL).encode(df[improve.TXT].fillna("").tolist(), batch_size=64,
                                      normalize_embeddings=True, show_progress_bar=True)
emb = [f"emb_{i}" for i in range(E.shape[1])]
df = pd.concat([df, pd.DataFrame(E, columns=emb)], axis=1)


def model(with_num):
    parts = [("emb", StandardScaler(), emb)]
    if with_num:
        parts.append(M._num_linear(num))
    return lambda: Pipeline([("pre", ColumnTransformer(parts)),
                             ("clf", LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000))])


# %%
base, base_sd = final.random_baseline_mean(df)
out = config.FIG_DIR.parent
for task in ("A", "B"):
    d, y, X, K = improve.task_data(df, task, num)
    data = (d, y, d[num + emb + [improve.TXT, "event"]], K)
    ref_row, ref = improve.evaluate("référence TF-IDF", "ref", task, data,
                                    lambda: M.make_pipe("logreg_num_tfidf", num, improve.TXT), None)
    rows = [ref_row]
    for name, with_num in (("embeddings seuls", False), ("embeddings + numérique", True)):
        row, _ = improve.evaluate(name, "emb", task, data, model(with_num), ref)
        rows.append(row)
    t = pd.DataFrame(rows)
    print(f"\n=== TÂCHE {task} (hasard véracité = {base:.3f} +/- {base_sd:.3f}) ===")
    print(t.round(3).to_string(index=False))
    t.to_csv(out / f"results_embeddings_{task}.csv", index=False, encoding="utf-8-sig")