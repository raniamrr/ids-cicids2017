"""Chargement et normalisation des CSV CIC-IDS2017 (version MachineLearningCVE).

Problèmes connus du dataset traités ici :
  * espaces parasites dans les noms de colonnes (' Destination Port') ;
  * colonne dupliquée 'Fwd Header Length' (pandas la renomme 'Fwd Header Length.1') ;
  * caractère corrompu dans les labels 'Web Attack \x96 ...' ;
  * valeurs 'Infinity' / NaN dans Flow Bytes/s et Flow Packets/s.
Référence sur les défauts du dataset : Engelen et al. 2021 ; Lanvin et al. 2022.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, RANDOM_STATE, SUBSAMPLE_FRAC

META_COLS = ["Label", "LabelRaw", "Day", "File", "pos", "row_id"]
# Colonnes présentes uniquement dans la version « TrafficLabelling / GeneratedLabelledFlows »
# (identifiants réseau et horodatage) : retirées pour obtenir les mêmes 77 variables que
# la version « MachineLearningCVE » et éviter d'apprendre des adresses/ports sources.
ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Protocol",
           "Timestamp", "SimillarHTTP"]


def normalize_label(s):
    """Remplace les caractères non ASCII corrompus par '-'."""
    return re.sub(r"[^\x20-\x7e]", "-", str(s).strip())


def map_label(raw):
    """Regroupe les 15 labels d'origine en familles d'attaques."""
    l = normalize_label(raw).lower()
    if l == "benign":
        return "BENIGN"
    if l.startswith("dos") or l == "ddos":
        return "DoS_DDoS"
    if l == "portscan":
        return "PortScan"
    if "patator" in l:
        return "BruteForce"
    if l.startswith("web attack"):
        return "WebAttack"
    if l == "bot":
        return "Bot"
    if l in ("heartbleed", "infiltration"):
        return "Rare"          # 11 et 36 flux : inexploitables, retirés (voir rapport)
    return "Unknown"


def feature_columns(df):
    return [c for c in df.columns if c not in META_COLS]


def load_raw(data_dir=None, frac=None, seed=RANDOM_STATE, verbose=True):
    """Charge tous les CSV du dossier. Retourne un DataFrame (features en float32)
    + colonnes méta : Label (famille), LabelRaw, Day, File, row_id, pos (position
    relative 0..1 dans le fichier, approximation de l'ordre temporel)."""
    data_dir = Path(data_dir or DATA_DIR)
    frac = SUBSAMPLE_FRAC if frac is None else frac
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"Aucun CSV dans {data_dir}. Téléchargez MachineLearningCSV.zip "
            "(CIC-IDS2017) et décompressez-le dans data/raw/ (voir README)."
        )
    parts = []
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = df.columns.str.strip()
        df = df.drop(columns=["Fwd Header Length.1"] + ID_COLS, errors="ignore")
        df = df.dropna(how="all")
        feats = [c for c in df.columns if c != "Label"]
        df[feats] = df[feats].apply(pd.to_numeric, errors="coerce").astype("float32")
        df["LabelRaw"] = df["Label"].map(normalize_label)
        df["Label"] = df["LabelRaw"].map(map_label)
        df["Day"] = f.name.split("-")[0].capitalize()
        df["File"] = f.stem
        df["row_id"] = np.arange(len(df))
        df["pos"] = df["row_id"] / len(df)
        if frac < 1:
            df = df.sample(frac=frac, random_state=seed).sort_index()
        parts.append(df)
        if verbose:
            print(f"{f.name:60s} {len(df):>9,d} lignes")
    out = pd.concat(parts, ignore_index=True)
    for c in ["Label", "LabelRaw", "Day", "File"]:
        out[c] = out[c].astype("category")
    if verbose:
        print(f"TOTAL : {len(out):,d} flux, {len(feature_columns(out))} variables")
    return out
