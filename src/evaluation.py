"""Métriques orientées sécurité : précision/rappel/F1, PR-AUC, FPR, temps d'inférence."""
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_curve)


# --------------------------------------------------------------------------- métriques
def benign_fpr(y_true, y_pred, benign=0):
    """FPR opérationnel : part des flux BENIGN classés comme n'importe quelle attaque."""
    m = np.asarray(y_true) == benign
    return float(((np.asarray(y_pred) != benign) & m).sum() / max(m.sum(), 1))


def attack_detection_rate(y_true, y_pred, benign=0):
    """Rappel 'binaire' : part des attaques signalées comme attaque (peu importe la famille)."""
    m = np.asarray(y_true) != benign
    return float(((np.asarray(y_pred) != benign) & m).sum() / max(m.sum(), 1))


def pr_auc_ovr(y_true, proba, classes_):
    """Average precision (aire sous la courbe PR) en one-vs-rest, par classe."""
    y_true = np.asarray(y_true)
    out = {}
    for k, c in enumerate(classes_):
        yb = y_true == c
        out[int(c)] = average_precision_score(yb, proba[:, k]) if yb.any() else np.nan
    return out


def summary_metrics(y_true, y_pred, proba=None, classes_=None, benign=0):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = np.unique(y_true)
    kw = dict(labels=labels, average="macro", zero_division=0)
    d = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, **kw),
        "recall_macro": recall_score(y_true, y_pred, **kw),
        "f1_macro": f1_score(y_true, y_pred, **kw),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "benign_fpr": benign_fpr(y_true, y_pred, benign),
        "attack_detection_rate": attack_detection_rate(y_true, y_pred, benign),
    }
    if proba is not None:
        ap = pr_auc_ovr(y_true, proba, classes_)
        d["pr_auc_macro"] = float(np.nanmean([ap[int(c)] for c in labels if int(c) in ap]))
    return d


def per_class_report(y_true, y_pred, names, proba=None, classes_=None):
    """Tableau par classe : précision, rappel, F1, FPR (one-vs-rest), PR-AUC, support."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ap = pr_auc_ovr(y_true, proba, classes_) if proba is not None else {}
    rows = []
    for k, n in enumerate(names):
        t, p = y_true == k, y_pred == k
        tp, fp = (t & p).sum(), (~t & p).sum()
        fn, tn = (t & ~p).sum(), (~t & ~p).sum()
        rows.append({
            "classe": n, "support": int(t.sum()),
            "precision": tp / max(tp + fp, 1), "rappel": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "FPR": fp / max(fp + tn, 1), "FN": int(fn), "FP": int(fp),
            "PR_AUC": ap.get(k, np.nan),
        })
    return pd.DataFrame(rows).set_index("classe")


def make_cv_scorer(names, benign=0):
    """Scorer multi-métriques pour cross_validate / RandomizedSearchCV (une seule passe predict_proba)."""
    def scorer(est, X, y):
        proba = est.predict_proba(X)
        cls = est.classes_
        pred = cls[proba.argmax(axis=1)]
        m = summary_metrics(y, pred, proba, cls, benign)
        out = {k: m[k] for k in ["f1_macro", "precision_macro", "recall_macro",
                                 "pr_auc_macro", "benign_fpr", "attack_detection_rate"]}
        rec = recall_score(y, pred, labels=cls, average=None, zero_division=0)
        for c, r in zip(cls, rec):
            out[f"recall_{names[c]}"] = r
        return out
    return scorer


def cv_summary(cv_res):
    """cross_validate -> DataFrame 'moyenne ± écart-type' lisible."""
    rows = {}
    for k, v in cv_res.items():
        if k.startswith("test_") or k in ("fit_time", "score_time"):
            rows[k.replace("test_", "")] = (np.mean(v), np.std(v))
    df = pd.DataFrame(rows, index=["mean", "std"]).T
    df["mean±std"] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(df["mean"], df["std"])]
    return df


# --------------------------------------------------------------------------- temps
def inference_time(pipe, X, n_batch=50_000, n_single=100, seed=42):
    """Temps d'inférence : ms/flux en lot et latence d'un flux isolé (même matériel pour tous)."""
    Xb = X.sample(min(n_batch, len(X)), random_state=seed)
    t0 = time.perf_counter()
    pipe.predict(Xb)
    dt = time.perf_counter() - t0
    t0 = time.perf_counter()
    for i in range(n_single):
        pipe.predict(Xb.iloc[[i]])
    single = (time.perf_counter() - t0) / n_single * 1000
    return {"ms_per_flow_batch": dt / len(Xb) * 1000, "flows_per_second": len(Xb) / dt,
            "latency_single_flow_ms": single}


# --------------------------------------------------------------------------- seuil / opérationnel
def threshold_for_fpr(y_true, proba, target_fpr, benign=0, classes_=None):
    """Calibre sur validation un seuil d'alerte tel que FPR <= target_fpr."""
    yb = (np.asarray(y_true) != benign).astype(int)
    classes_ = np.asarray(classes_ if classes_ is not None else np.arange(proba.shape[1]))
    benign_col = int(np.where(classes_ == benign)[0][0])
    score = 1.0 - proba[:, benign_col]
    fpr, tpr, thr = roc_curve(yb, score)
    ok = np.where(fpr <= target_fpr)[0]
    i = ok[-1]
    return {"threshold": float(thr[i]), "fpr": float(fpr[i]), "tpr": float(tpr[i])}


def predict_with_attack_threshold(proba, classes_, threshold, benign=0):
    """Prédit BENIGN sous le seuil, sinon la famille d'attaque la plus probable.

    Le score d'alerte est 1 - P(BENIGN). Cette règle permet de régler le compromis
    faux positifs/rappel sans modifier les probabilités du classifieur.
    """
    proba = np.asarray(proba)
    classes_ = np.asarray(classes_)
    benign_col = int(np.where(classes_ == benign)[0][0])
    attack_cols = np.where(classes_ != benign)[0]
    if len(attack_cols) == 0:
        raise ValueError("Le modèle doit contenir au moins une classe d'attaque.")
    score = 1.0 - proba[:, benign_col]
    pred = np.full(len(proba), benign, dtype=classes_.dtype)
    flagged = score >= threshold
    if flagged.any():
        best_attack_col = attack_cols[np.argmax(proba[flagged][:, attack_cols], axis=1)]
        pred[flagged] = classes_[best_attack_col]
    return pred


def alerts_per_hour(fpr, flows_per_hour=1_000_000, benign_share=0.99):
    """Nombre de fausses alertes/heure attendues pour un FPR donné."""
    return fpr * flows_per_hour * benign_share


# --------------------------------------------------------------------------- figures
def plot_confusion(y_true, y_pred, names, title="", ax=None):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)), normalize="true")
    ax = ax or plt.gca()
    sns.heatmap(cm, annot=True, fmt=".3f", cmap="Blues", vmin=0, vmax=1, cbar=False,
                xticklabels=names, yticklabels=names, ax=ax)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
    ax.set_title(title)
    return ax
