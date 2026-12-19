"""Vérifie en 10 s que les CSV dans data/raw sont utilisables.  Usage : python tools/check_dataset.py"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_DIR

files = sorted(DATA_DIR.glob("*.csv"))
print(f"Dossier : {DATA_DIR}\nFichiers CSV trouvés : {len(files)} (attendu : 8)")
for f in files:
    head = pd.read_csv(f, encoding="latin-1", nrows=5)
    cols = head.columns.str.strip()
    kind = "TrafficLabelling (avec IP/Timestamp)" if "Flow ID" in cols else "MachineLearningCVE"
    print(f"  {f.name:62s} {f.stat().st_size/1e6:7.1f} Mo  {len(cols)} colonnes  -> {kind}")
print("\nOK si 8 fichiers, 79 colonnes (MachineLearningCVE) ou ~85 (TrafficLabelling) et dernière colonne = Label.")
