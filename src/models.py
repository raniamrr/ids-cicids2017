"""Pipelines de modèles : filtrage, sélection, mise à l'échelle, gestion du déséquilibre.

Tout est dans un sklearn/imblearn Pipeline => en validation croisée, chaque étape
est ré-ajustée sur le pli d'entraînement uniquement (pas de fuite vers le pli de validation).
"""
import numpy as np
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from .config import CORR_THRESHOLD, RANDOM_STATE, SELECT_THRESHOLD
from .preprocessing import signed_log1p

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:          # xgboost absent : repli sur HistGradientBoosting (même famille)
    HAS_XGB = False

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMB = True
except Exception:
    HAS_IMB = False

MODEL_NAMES = ["lr", "dt", "rf", "gb"]
MODEL_LABELS = {"lr": "Logistic Regression", "dt": "Decision Tree", "rf": "Random Forest",
                "gb": "XGBoost" if HAS_XGB else "HistGradientBoosting"}
UNDER_N = 5000          # plafond par classe pour la stratégie 'undersample'
SMOTE_TARGET = 10000    # effectif cible pour les classes minoritaires (SMOTE)


# --------------------------------------------------------------------------- briques
class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Supprime les variables dont |corrélation| > seuil avec une variable déjà gardée."""

    def __init__(self, threshold=CORR_THRESHOLD, max_rows=200_000, random_state=RANDOM_STATE):
        self.threshold = threshold
        self.max_rows = max_rows
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        if len(X) > self.max_rows:
            rng = np.random.RandomState(self.random_state)
            X = X[rng.choice(len(X), self.max_rows, replace=False)]
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
        keep = np.ones(corr.shape[0], dtype=bool)
        for j in range(corr.shape[0]):
            if keep[j]:
                keep[j + 1:][corr[j, j + 1:] > self.threshold] = False
        self.keep_ = keep
        self.n_features_in_ = len(keep)
        return self

    def get_support(self, indices=False):
        return np.where(self.keep_)[0] if indices else self.keep_

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]


class UnderSampledClassifier(ClassifierMixin, BaseEstimator):
    """Sous-échantillonne chaque classe (max_per_class) DANS fit() => appliqué uniquement
    sur les données d'entraînement du pli, jamais sur la validation."""

    def __init__(self, estimator, max_per_class=UNDER_N, random_state=RANDOM_STATE):
        self.estimator = estimator
        self.max_per_class = max_per_class
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        keep = []
        for k in np.unique(y):
            idx = np.where(y == k)[0]
            keep.append(idx if len(idx) <= self.max_per_class
                        else rng.choice(idx, self.max_per_class, replace=False))
        keep = np.concatenate(keep)
        self.estimator_ = clone(self.estimator).fit(X[keep], y[keep])
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class BalancedWeightClassifier(ClassifierMixin, BaseEstimator):
    """Équivalent de class_weight='balanced' pour les estimateurs qui n'ont que sample_weight."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        sw = compute_sample_weight("balanced", y)
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=sw)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def _smote_strategy(y):
    from collections import Counter
    c = Counter(y)
    target = min(max(c.values()), SMOTE_TARGET)
    return {k: target for k, v in c.items() if v < target}


# --------------------------------------------------------------------------- modèles
def make_estimator(name, seed=RANDOM_STATE):
    if name == "lr":
        return LogisticRegression(max_iter=300, random_state=seed)
    if name == "dt":
        return DecisionTreeClassifier(random_state=seed)
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
    if name == "gb":
        if HAS_XGB:
            return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 tree_method="hist", n_jobs=-1, random_state=seed,
                                 eval_metric="mlogloss")
        return HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    raise ValueError(name)


def is_wrapped(name, imbalance):
    """Le classifieur final est-il enveloppé (=> préfixe 'clf__estimator__' pour les paramètres) ?"""
    return imbalance == "undersample" or (imbalance == "class_weight" and name == "gb")


def build_pipeline(name, imbalance="none", filters=True, select=SELECT_THRESHOLD,
                   select_max_features=None, corr_threshold=CORR_THRESHOLD, seed=RANDOM_STATE):
    """Pipeline complet.
    filters : variance nulle + corrélation > seuil
    select  : seuil SelectFromModel ('mean', 'median', ...) ou None
    imbalance : none | class_weight | undersample | smote
    """
    steps = []
    if filters:
        steps += [("var", VarianceThreshold(0.0)), ("corr", CorrelationFilter(corr_threshold))]
    if select is not None or select_max_features:
        sel = RandomForestClassifier(n_estimators=40, max_samples=0.3, n_jobs=-1,
                                     class_weight="balanced_subsample", random_state=seed)
        steps.append(("select", SelectFromModel(
            sel, threshold=-np.inf if select_max_features else select,
            max_features=select_max_features)))

    scaled = False
    if name == "lr" or imbalance == "smote":     # SMOTE = distances => mise à l'échelle
        steps += [("log", FunctionTransformer(signed_log1p)), ("scale", StandardScaler())]
        scaled = True

    est = make_estimator(name, seed)
    if imbalance == "class_weight":
        if name == "gb":
            est = BalancedWeightClassifier(est)
        else:
            est.set_params(class_weight="balanced")
    elif imbalance == "undersample":
        est = UnderSampledClassifier(est)
    elif imbalance == "smote":
        if not HAS_IMB:
            raise ImportError("imbalanced-learn requis pour SMOTE : pip install imbalanced-learn")
        steps.append(("smote", SMOTE(sampling_strategy=_smote_strategy, k_neighbors=5,
                                     random_state=seed)))
    elif imbalance != "none":
        raise ValueError(imbalance)

    steps.append(("clf", est))
    return (ImbPipeline if imbalance == "smote" else Pipeline)(steps)


def param_distributions(name, imbalance="none"):
    p = "clf__" + ("estimator__" if is_wrapped(name, imbalance) else "")
    if name == "lr":
        d = {"C": loguniform(1e-2, 1e2)}
    elif name == "dt":
        d = {"max_depth": [10, 20, 30, None], "min_samples_leaf": [1, 2, 5, 10],
             "criterion": ["gini", "entropy"]}
    elif name == "rf":
        d = {"n_estimators": [100, 200, 300], "max_depth": [None, 20, 30],
             "min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.3]}
    elif name == "gb" and HAS_XGB:
        d = {"n_estimators": [150, 300], "max_depth": [4, 6, 8],
             "learning_rate": loguniform(0.03, 0.3), "subsample": [0.7, 1.0],
             "colsample_bytree": [0.6, 1.0]}
    else:
        d = {"max_iter": [150, 300], "learning_rate": loguniform(0.03, 0.3),
             "max_depth": [None, 6, 10], "min_samples_leaf": [20, 50],
             "l2_regularization": [0.0, 1.0]}
    return {p + k: v for k, v in d.items()}


def selected_feature_names(pipe, feature_names):
    """Noms des variables restantes après les étapes de filtrage/sélection du pipeline."""
    names = np.asarray(feature_names)
    for _, step in pipe.steps[:-1]:
        if hasattr(step, "get_support"):
            names = names[step.get_support()]
    return [str(n) for n in names]
