"""Petites fonctions utilitaires (sauvegarde figures/tableaux, affichage)."""
import matplotlib.pyplot as plt
from .config import FIG_DIR, TABLE_DIR


def save_fig(name, dpi=150):
    path = FIG_DIR / name
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def save_table(df, name):
    path = TABLE_DIR / name
    df.to_csv(path)
    return path


def show(obj):
    """display() dans Jupyter, print() sinon (exécution en script)."""
    try:
        from IPython.display import display
        display(obj)
    except Exception:
        print(obj)
