"""Nettoyage, dédoublonnage, découpage train/test et échantillonnage.

Principe anti-fuite : (1) on dédoublonne AVANT le split, (2) le split est fait sur la
distribution réelle, (3) le plafonnement par classe ne touche que le TRAIN,
(4) toute transformation apprise (scaler, sélection...) vit dans un Pipeline
et n'est ajustée que sur les données d'entraînement.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import CLASS_ORDER, RANDOM_STATE, TEST_SIZE
from .loading import META_COLS, feature_columns


def clean(df, drop_rare=True, dedup=True):
    """Retire inf/NaN, classes quasi vides et doublons. Retourne (df_propre, stats)."""
    feats = feature_columns(df)
    n = len(df)
    stats = {"n_raw": n}

    inf_rows = np.zeros(n, dtype=bool)
    nan_rows = np.zeros(n, dtype=bool)
    for c in feats:                      # colonne par colonne : économe en RAM
        v = df[c].to_numpy()
        inf_rows |= np.isinf(v)
        nan_rows |= np.isnan(v)
    bad = inf_rows | nan_rows
    stats["rows_with_inf"] = int(inf_rows.sum())
    stats["rows_with_nan_only"] = int((nan_rows & ~inf_rows).sum())
    stats["removed_nonfinite_by_class"] = df.loc[bad, "Label"].astype(str).value_counts().to_dict()
    df = df.loc[~bad]

    if drop_rare:
        stats["rare_dropped"] = df.loc[df["Label"] == "Rare", "LabelRaw"].astype(str).value_counts().to_dict()
        df = df.loc[df["Label"] != "Rare"]
    df = df.loc[df["Label"] != "Unknown"]

    # Doublons : empreinte des variables. Un même vecteur associé à plusieurs
    # labels est ambigu ; on retire tout le groupe pour éviter qu'un exemplaire
    # identique se retrouve dans train et test avec des étiquettes contradictoires.
    h = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
    y = df["Label"].astype(str).to_numpy()
    key = pd.DataFrame({"h": h, "y": y}, index=df.index)
    conflicting = key.groupby("h")["y"].nunique()
    conflict_hashes = conflicting[conflicting > 1].index
    conflict_rows = key["h"].isin(conflict_hashes)
    stats["conflicting_feature_groups"] = int((conflicting > 1).sum())
    stats["conflicting_rows_removed"] = int(conflict_rows.sum())
    df = df.loc[~conflict_rows]
    key = key.loc[~conflict_rows]

    # Les doublons restants ont le même vecteur ET le même label.
    dup = key.duplicated().to_numpy()
    stats["n_duplicates"] = int(dup.sum())
    stats["dups_by_class"] = df.loc[dup, "Label"].astype(str).value_counts().to_dict()
    if dedup:
        df = df.loc[~dup]

    stats["n_clean"] = len(df)
    out = df.reset_index(drop=True)
    for c in ["Label", "LabelRaw", "Day", "File"]:
        out[c] = out[c].astype(str).astype("category")
    return out, stats


def encode_labels(df):
    present = set(df["Label"].astype(str))
    classes = [c for c in CLASS_ORDER if c in present]
    mapping = {c: i for i, c in enumerate(classes)}
    y = df["Label"].astype(str).map(mapping).to_numpy(dtype=int)
    return classes, y


def cap_per_class(y, cap, seed=RANDOM_STATE):
    """Indices (triés) d'un sous-échantillon avec au plus `cap` éléments par classe."""
    rng = np.random.RandomState(seed)
    keep = []
    for k in np.unique(y):
        idx = np.where(y == k)[0]
        keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
    return np.sort(np.concatenate(keep))


def split_data(df, test_size=TEST_SIZE, seed=RANDOM_STATE):
    """Split stratifié 80/20 sur la distribution RÉELLE (le test n'est pas rééquilibré)."""
    feats = feature_columns(df)
    classes, y = encode_labels(df)
    idx_tr, idx_te = train_test_split(
        np.arange(len(df)), test_size=test_size, stratify=y, random_state=seed
    )
    meta = [c for c in META_COLS if c in df.columns]
    return dict(
        X_train=df.iloc[idx_tr][feats].reset_index(drop=True),
        X_test=df.iloc[idx_te][feats].reset_index(drop=True),
        y_train=y[idx_tr], y_test=y[idx_te],
        meta_train=df.iloc[idx_tr][meta].reset_index(drop=True),
        meta_test=df.iloc[idx_te][meta].reset_index(drop=True),
        classes=classes, features=feats,
    )


def signed_log1p(X):
    """log1p symétrique : compresse les queues lourdes (utile pour LR / SMOTE)."""
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))
