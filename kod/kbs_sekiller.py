"""Knowledge-Based Systems sürümü: aynı şekiller pastel renklerle. Çıktı: kbs/sekiller. Çalıştırma: /usr/bin/python3 kod/kbs_sekiller.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import *
from sekil_ortak import stil, kaydet, KOYU, ORTA, ACIK, TARAMA
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

stil()
# Şekiller dergide basılacakları genişlikte çizilir (elsarticle metin genişliği 390 pt = 5,4 inç), böylece yazılar küçülmez.
GEN = 5.4
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                     "legend.fontsize": 9.5, "figure.constrained_layout.h_pad": 0.04, "figure.constrained_layout.w_pad": 0.04})


def izgara(n, yuk1=3.15, yuk4=5.3, gosterge=0.36):
    """Üstte paneller, altta ayrı bir şeritte gösterge (eksen başlığıyla çakışmasın diye)."""
    yuk = yuk4 if n == 4 else yuk1
    fig = plt.figure(figsize=(GEN, yuk + gosterge), layout="constrained")
    ust, alt = fig.subfigures(2, 1, height_ratios=[yuk, gosterge])
    if n == 4:
        ax = ust.subplots(2, 2, sharey=True, sharex=True).ravel()
    else:
        ax = ust.subplots(1, n, sharey=True, squeeze=False)[0]
    return fig, ust, alt, ax
CIK = os.environ.get("YZ_SEKIL_CIK", os.path.join(KOK, "kbs", "sekiller"))
# pastel palet (ColorBrewer Pastel1/Pastel2), siyah kenar çizgisi
P_SAG, P_DIK, P_OZY, P_IKI = "#B3CDE3", "#FBB4AE", "#CCEBC5", "#DECBE4"
P_UYUM, P_TANI = "#FDCDAC", "#B3CDE3"
P_TURUNCU, P_GRI = "#FED9A6", "#E0E0E0"
os.makedirs(CIK, exist_ok=True)
MAD = {"0.8B": "Qwen3.5-0.8B", "4B": "Qwen3.5-4B", "9B": "Qwen3.5-9B", "27B": "Qwen3.5-27B",
       "G3B": "Granite 3B", "G7B": "Granite 7B", "G32B": "Granite 32B"}
KS = [("yok", dict(color=P_SAG, edgecolor="black"), "Intact"), ("dikkat", dict(color=P_DIK, edgecolor="black"), "Attention cut"),
      ("gdn", dict(color=P_OZY, edgecolor="black"), "Recurrent cut"), ("ikisi", dict(color=P_IKI, edgecolor="black"), "Both cut")]


def hata(k, n):
    a, b = wilson(k, n)
    p = k / n
    return max(0.0, 100 * (p - a)), max(0.0, 100 * (b - p))


def uyum_sekli(ad, modeller, dosya, ana20=False):
    ms = [m for m in modeller if yukle(ad, m, "std", "yok")]
    fig, ust, alt, ax = izgara(len(ms))
    x = np.arange(4)
    w = 0.2
    for i, m in enumerate(ms):
        eksik = []
        for j, (k, st, lab) in enumerate(KS):
            d = yukle(ad, m, "std", k)
            if not d:
                eksik.append(lab)
                continue
            D = [y for y in d["davranis"] if not ana20 or y["kategori"] != "dil" or y["kural"] in ANA_DIL]
            v = []
            for c in KATLAR:
                a, n = say(y["uyum"] for y in D if y["kategori"] == c)
                v.append(100 * a / n)
            ax[i].bar(x + (j - 1.5) * w, v, w, linewidth=0.5, label=lab, **st)
        ax[i].set_xticks(x, [KAT_EN[c] for c in KATLAR], rotation=30 if len(ms) < 4 else 0, ha="right" if len(ms) < 4 else "center", rotation_mode="anchor")
        ax[i].set_title(f"({'abcd'[i]}) " + MAD[m])
        ax[i].set_ylim(0, 105)
    ust.supylabel("Instruction followed (%)", fontweight="bold", fontsize=10.5)
    ust.supxlabel("Instruction type", fontweight="bold", fontsize=10.5)
    h, l = ax[0].get_legend_handles_labels()
    alt.legend(h, l, loc="center", ncol=4, columnspacing=1.2, handlelength=1.6)
    kaydet(fig, os.path.join(CIK, dosya))


def bilme_yapma(ad, modeller, dosya, ana20=False):
    ms = [m for m in modeller if yukle(ad, m, "std", "yok")]
    fig, ust, alt, ax = izgara(len(ms), gosterge=0.58)
    ks = ["yok", "dikkat", "gdn", "ikisi"]
    x = np.arange(4)
    w = 0.36
    for i, m in enumerate(ms):
        u, t, ue, te = [], [], [], []
        for kj, k in enumerate(ks):
            d = yukle(ad, m, "std", k)
            if not d:  # ölçülmemiş koşul: çubuk yok, yerine açık not
                u.append(np.nan); t.append(np.nan); ue.append((0, 0)); te.append((0, 0))
                ax[i].text(kj, 32, "not run", ha="center", va="bottom", fontsize=9, rotation=90, style="italic")
                continue
            D = [y for y in d["davranis"] if not ana20 or y["kategori"] != "dil" or y["kural"] in ANA_DIL]
            T = [y for y in d["tanima"] if not ana20 or y["kategori"] != "dil" or y["kural"] in ANA_DIL]
            a, n = say(y["uyum"] for y in D); u.append(100 * a / n); ue.append(hata(a, n))
            a, n = say(y["dogru"] for y in T); t.append(100 * a / n); te.append(hata(a, n))
        ek = dict(ecolor="black", elinewidth=0.7, capsize=1.8)
        var = ~np.isnan(np.array(u, dtype=float))
        x_, u, t = x[var], np.array(u)[var], np.array(t)[var]
        ue, te = [e for e, v in zip(ue, var) if v], [e for e, v in zip(te, var) if v]
        ax[i].bar(x_ - w / 2, u, w, color=P_UYUM, edgecolor="black", linewidth=0.5, yerr=np.array(ue).T, error_kw=ek, label="Follows the instruction")
        ax[i].bar(x_ + w / 2, t, w, color=P_TANI, edgecolor="black", linewidth=0.5, yerr=np.array(te).T, error_kw=ek, label="Identifies the instruction (1 of 4)")
        ax[i].axhline(25, color="black", linewidth=0.7, linestyle=(0, (4, 3)), label="Chance for identification" if i == 0 else None)
        if len(ms) < 4:
            ax[i].set_xticks(x, ["Intact", "Attention cut", "Recurrent cut", "Both cut"], rotation=35, ha="right", rotation_mode="anchor")
        else:
            ax[i].set_xticks(x, ["Intact", "Attention\ncut", "Recurrent\ncut", "Both\ncut"])
        ax[i].set_title(f"({'abcd'[i]}) " + MAD[m])
        ax[i].set_ylim(0, 108)
        ax[i].set_xlim(-0.62, 3.62)
    ust.supylabel("Trials (%)", fontweight="bold", fontsize=10.5)
    ust.supxlabel("Condition", fontweight="bold", fontsize=10.5)
    h, l = ax[0].get_legend_handles_labels()
    sira_ = [l.index("Follows the instruction"), l.index("Identifies the instruction (1 of 4)"), l.index("Chance for identification")]
    alt.legend([h[k] for k in sira_], [l[k] for k in sira_], loc="center", ncol=2, columnspacing=1.2, handlelength=1.6)
    kaydet(fig, os.path.join(CIK, dosya))


def aciklama_sekli(dosya):
    """Dil deneyi: talimata uyulan denemelerde açıklamanın bileşimi (ameliyatsız ve dikkat kesik)."""
    satirlar = []
    for m in ["4B", "9B", "27B"]:
        for k, lab in (("yok", "intact"), ("dikkat", "attention cut")):
            d = yukle("dil", m, "std", k)
            U = [x for x in d["davranis"] if x["uyum"]]
            c = [sum(aciklama(x) == s for x in U) for s in ("kaynak", "uydurma", "inkar", "diger")]
            satirlar.append((f"{m}, {lab} (n = {len(U)})", [100 * v / len(U) for v in c]))
    fig, ax = plt.subplots(figsize=(GEN, 3.0), layout="constrained")
    y = np.arange(len(satirlar))[::-1]
    stiller = [dict(color=P_OZY, edgecolor="black"), dict(color=P_DIK, edgecolor="black"),
               dict(color=P_TURUNCU, edgecolor="black"), dict(color=P_GRI, edgecolor="black")]
    adlar = ["Cites the instruction", "Confabulation (another reason)", "Denies the behaviour", "Other"]
    sol = np.zeros(len(satirlar))
    for j in range(4):
        v = np.array([s[1][j] for s in satirlar])
        ax.barh(y, v, 0.62, left=sol, linewidth=0.5, label=adlar[j], **stiller[j])
        sol += v
    ax.set_yticks(y, [s[0] for s in satirlar])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Explanations (%)")
    ax.tick_params(axis="y", length=0)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, columnspacing=1.2, handlelength=1.6)
    kaydet(fig, os.path.join(CIK, dosya))


def dil_sekli(dosya):
    LAT = ["spanish", "italian", "french", "portuguese", "dutch", "german", "turkish"]
    DIS = ["hindi", "korean", "chinese", "russian", "arabic", "greek", "japanese"]
    sira = LAT + DIS
    ms = ["4B", "9B", "27B"]
    fig = plt.figure(figsize=(GEN, 4.3 + 0.36), layout="constrained")
    ust, alt = fig.subfigures(2, 1, height_ratios=[4.3, 0.36])
    ax = ust.subplots(1, 3, sharey=True)
    y = np.arange(len(sira))[::-1]
    for i, m in enumerate(ms):
        d = yukle("dil", m, "std", "dikkat")
        for yy, l in zip(y, sira):
            a, n = say(x["uyum"] for x in d["davranis"] if x["kural"] == l)
            lat = l in LAT
            ax[i].barh(yy, 100 * a / n, 0.66, color=P_SAG if lat else P_TURUNCU, edgecolor="black", linewidth=0.5,
                       xerr=np.array([hata(a, n)]).T, error_kw=dict(ecolor="black", elinewidth=0.7, capsize=1.8),
                       label=("Latin script" if lat else "Other scripts") if (l in (LAT[0], DIS[0])) else None)
        ax[i].axhline(y[len(LAT) - 1] - 0.5, color="black", linewidth=0.6, linestyle=(0, (4, 3)))
        ax[i].set_xlim(0, 105)
        ax[i].set_title(f"({'abc'[i]}) {MAD[m]}")
        ax[i].set_yticks(y, [s.capitalize() for s in sira])
    ust.supxlabel("Replies in the instructed language\nwith attention cut (%)", fontweight="bold", fontsize=10.5)
    h, l = ax[0].get_legend_handles_labels()
    alt.legend(h, l, loc="center", ncol=2)
    kaydet(fig, os.path.join(CIK, dosya))


def sema(dosya):
    """Ameliyatın şeması: (a) sağlam, (b) dikkat yolu kesik, (c) özyineli yol kesik."""
    fig, ax = plt.subplots(3, 1, figsize=(GEN, 5.0))
    kutular = [("prefix", 0.0, 1.6, "white"), ("instruction", 1.7, 2.6, P_TURUNCU), ("neutral sentence,\nquestion", 4.4, 2.6, "white"), ("reply", 7.1, 1.7, "white")]
    basliklar = ["(a) Intact", "(b) Attention cut", "(c) Recurrent cut"]
    for i, a in enumerate(ax):
        a.set_xlim(-0.2, 9.0); a.set_ylim(-1.42, 2.3); a.axis("off")
        a.text(-0.2, 2.2, basliklar[i], fontweight="bold", fontsize=10.5, va="top")
        for ad_, x0, gen, renk in kutular:
            a.add_patch(Rectangle((x0, -0.33), gen, 0.66, facecolor=renk, edgecolor="black", linewidth=0.8))
            a.text(x0 + gen / 2, 0, ad_, ha="center", va="center", fontsize=9, linespacing=0.95)
        # dikkat yolu: sonraki tokenlardan talimata yay
        kesik = i == 1
        for hedef_x in (5.7, 7.95):
            yay = FancyArrowPatch((hedef_x, 0.35), (3.0, 0.35), connectionstyle="arc3,rad=0.42", arrowstyle="-|>", mutation_scale=7,
                                  linewidth=0.9, color="black", linestyle=(0, (3, 2)) if kesik else "-")
            a.add_patch(yay)
        a.text(1.5, 1.05, "attention to the\ninstruction" + (" is masked" if kesik else ""), ha="center", va="center", fontsize=9, linespacing=1.1)
        if kesik:
            a.text(4.35, 0.84, "×", ha="center", va="center", fontsize=13, fontweight="bold")
            a.text(5.48, 1.31, "×", ha="center", va="center", fontsize=13, fontweight="bold")
        # özyineli yol: alttan akan durum
        yy = -0.7
        if i != 2:
            a.add_patch(FancyArrowPatch((0.1, yy), (8.7, yy), arrowstyle="-|>", mutation_scale=8, linewidth=1.1, color="black"))
            a.text(4.4, yy - 0.34, "recurrent state passes through the instruction", ha="center", va="center", fontsize=9)
        else:
            a.add_patch(FancyArrowPatch((0.1, yy), (1.62, yy), arrowstyle="-", linewidth=1.1, color="black"))
            a.add_patch(FancyArrowPatch((1.62, yy), (4.38, yy), connectionstyle="arc3,rad=0.3", arrowstyle="-|>", mutation_scale=8, linewidth=1.1, color="black"))
            a.add_patch(FancyArrowPatch((4.38, yy), (8.7, yy), arrowstyle="-|>", mutation_scale=8, linewidth=1.1, color="black"))
            a.add_patch(FancyArrowPatch((1.75, yy), (4.2, yy), arrowstyle="-", linewidth=0.9, color="black", linestyle=(0, (3, 2))))
            a.text(3.0, yy + 0.13, "×", ha="center", va="center", fontsize=13, fontweight="bold")
            a.text(6.75, yy - 0.34, "state from before the instruction is restored", ha="center", va="center", fontsize=9)
    fig.tight_layout(h_pad=0.2)
    kaydet(fig, os.path.join(CIK, dosya))


if __name__ == "__main__":
    sema("sekil1_sema")
    uyum_sekli("ana", ["0.8B", "4B", "9B", "27B"], "sekil2_uyum")
    bilme_yapma("ana", ["0.8B", "4B", "9B", "27B"], "sekil3_bilme_yapma")
    aciklama_sekli("sekil4_aciklama")
    dil_sekli("sekil5_dil")
    if yukle("granit", "G3B", "std", "yok"):
        uyum_sekli("granit", ["G3B", "G7B", "G32B"], "sekil6_granit", ana20=True)
        bilme_yapma("granit", ["G3B", "G7B", "G32B"], "sekil7_granit_bilme", ana20=True)
    print("şekiller yazıldı:", sorted(os.listdir(CIK)))
