# %% diagnostic : pourquoi 2x plus de tweets, et à quoi ressemblent les annotations de rumeurs
import sys, json
from pathlib import Path
from collections import Counter
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src import collect_pheme as cp

def count_nodes(d):
    """Compte les ids dans un structure.json (dict imbriqué, feuilles = [])."""
    return sum(1 + count_nodes(v) for v in d.values()) if isinstance(d, dict) else 0

threads = cp.find_thread_dirs()
n_src = n_react = n_struct = 0
ids = Counter()
combos = Counter()
unlabeled_examples = []

for t in threads:
    src = cp.get_source_dir(t)
    s = cp.json_files(src) if src else []
    rdir = t / "reactions"
    r = cp.json_files(rdir) if rdir.is_dir() else []
    n_src += len(s); n_react += len(r)
    for f in s + r:
        ids[f.stem] += 1
    n_struct += count_nodes(json.loads((t / "structure.json").read_text(encoding="utf-8")))
    if cp.infer_event_and_kind(t)[1] == "rumours":
        ann = json.loads((t / "annotation.json").read_text(encoding="utf-8"))
        combos[(ann.get("misinformation"), ann.get("true"))] += 1
        if "misinformation" not in ann and "true" not in ann and len(unlabeled_examples) < 3:
            unlabeled_examples.append((t.name, ann))

print("fichiers source :", n_src, "| fichiers reactions :", n_react)
print("ids dans structure.json :", n_struct)
print("ids de tweets distincts :", len(ids), "| ids présents plus d'une fois :",
      sum(1 for c in ids.values() if c > 1))
print("\nCombinaisons (misinformation, true) chez les rumeurs :")
for k, v in combos.most_common():
    print("  ", k, "->", v)
print("\nExemples d'annotations sans misinformation/true :")
for e in unlabeled_examples:
    print("  ", e)