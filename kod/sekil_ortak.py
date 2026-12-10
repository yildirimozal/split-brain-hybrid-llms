"""Dergi biçimi: Times New Roman, kalın eksen etiketleri, tam çerçeve, içe çentik, ızgara yok, gri tonlama."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOYU, ORTA, ACIK = "#404040", "#8c8c8c", "#d0d0d0"
TARAMA = "////"


def stil():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.linewidth": 0.8,
        "axes.grid": False,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2, "ytick.minor.size": 2,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    })


def kaydet(fig, yol_kok):
    fig.savefig(yol_kok + ".png", dpi=300, bbox_inches="tight")
    fig.savefig(yol_kok + ".pdf", bbox_inches="tight")
    plt.close(fig)
