"""Régénère tout depuis data/raw : lance les notebooks NN_*.py dans l'ordre.
Usage : python run_all.py            (tout)
        python run_all.py --skip 1 2 (saute les phases 1 et 2, ex. pour éviter les téléchargements)
        python run_all.py --only 5   (une seule phase)"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip", type=int, nargs="*", default=[])
    ap.add_argument("--only", type=int, nargs="*", default=[])
    a = ap.parse_args()

    scripts = sorted(p for p in (ROOT / "notebooks").glob("*.py") if re.match(r"^\d{2}_", p.name))
    for p in scripts:
        n = int(p.name[:2])
        if n in a.skip or (a.only and n not in a.only):
            print(f"-- saut : {p.name}")
            continue
        print(f"\n===== {p.name} =====")
        t0 = time.time()
        r = subprocess.run([sys.executable, str(p)], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"Échec dans {p.name} (code {r.returncode}), arrêt.")
        print(f"===== {p.name} terminé en {time.time() - t0:.0f}s =====")


if __name__ == "__main__":
    main()