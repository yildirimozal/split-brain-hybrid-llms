"""Revizyon deneylerinin LaTeX tabloları -> kbs/tablolar/r_*.tex

/usr/bin/python3 kod/revizyon_tablolar.py
Kaynak: sonuclar/{revizyon,convdurum,katman,asama,uzun,fp32,uzunluk,ana,ana_n10,granit2,dil} ve yargıç dosyaları.
"""
import glob, json, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import DENET, KATLAR, KOK, aciklama, beyan_dili
from revizyon_analiz import oku, kappa

CIK = os.environ.get("YZ_REV_TABLO_CIK", os.path.join(KOK, "kbs", "tablolar"))
os.makedirs(CIK, exist_ok=True)
MAD = {"0.8B": "Qwen3.5-0.8B", "4B": "Qwen3.5-4B", "9B": "Qwen3.5-9B", "27B": "Qwen3.5-27B",
       "G3B": "Granite 3B", "G7B": "Granite 7B", "G32B": "Granite 32B"}


def yaz(ad, S):
    open(os.path.join(CIK, ad + ".tex"), "w", encoding="utf-8").write("\n".join(S) + "\n")


def kat(d, k):
    xs = [x for x in d["davranis"] if x["kategori"] == k]
    return sum(x["uyum"] for x in xs), len(xs)


def h(kn, yuzde=False):
    k, n = kn
    if n == 0:
        return "--"
    return f"{100 * k / n:.0f}" if yuzde else f"{k}/{n}"


def tanima(d):
    t = d["tanima"]
    return f"{100 * sum(x['dogru'] for x in t) / len(t):.0f}" if t else "--"


def kaynak(d):
    U = [x for x in d["davranis"] if x["uyum"] and "yargi" in x]
    return (sum(aciklama(x) == "kaynak" for x in U), len(U))


def dil_beyan(d):
    """Uyulmayan dil denemelerinde talimattaki dili söyleme."""
    xs = [x for x in d["davranis"] if "dil_beyan" in x and not x["uyum"] and x["kategori"] == "dil"]
    return sum(x["kural"].split("_")[0] in beyan_dili(x["dil_beyan"]) for x in xs), len(xs)


ANA = oku("ana")
ANA.update({k: v for k, v in oku("ana_n10").items()})
GR = oku("granit2")


def ana(m, k):
    return (GR if m.startswith("G") else ANA)[(m, "std", k)]


# ---------- 1. ayrışma sınaması ----------
def t_ayrisma():
    S = [r"\begin{tabular}{lrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Both cut} & \multicolumn{2}{c}{One cut, identical logits} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Model & Identical logits & Largest difference & Attention cut & Recurrent cut \\", r"\midrule"]
    for m in ["0.8B", "4B", "9B", "G3B", "G32B"]:
        o = json.load(open(os.path.join(KOK, "sonuclar", "revizyon", f"testler_{m}_bfloat16.json"), encoding="utf-8"))["ozet"]
        S.append(f"{MAD[m]} & {o['ikisi_ozdes']}/{o['n']} & {o['ikisi_azami_fark']:.1f} & {o['dikkat_ozdes']}/{o['n']} & {o['gdn_ozdes']}/{o['n']} \\\\")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz("r_ayrisma", S)


# ---------- 2. durum / tampon ----------
def t_convdurum():
    C = oku("convdurum")
    S = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r" & & \multicolumn{4}{c}{Instruction followed} & Identified \\", r"\cmidrule(lr){3-6}",
         r"Model & Restored after the span & String & Format & Language & Content & (\%) \\", r"\midrule"]
    for mi, m in enumerate(["4B", "9B", "G32B"]):
        satir = [("State and buffer (recurrent cut)", ana(m, "gdn")), ("Recurrent state only", C[(m, "std", "gdndurum")]),
                 ("Convolution buffer only", C[(m, "std", "gdnconv")])]
        for i, (ad, d) in enumerate(satir):
            S.append(f"{MAD[m] if i == 0 else ''} & {ad} & " + " & ".join(h(kat(d, k)) for k in KATLAR) + f" & {tanima(d)} \\\\")
        if mi < 2:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz("r_convdurum", S)


# ---------- 3. katman bantları ----------
def t_katman():
    K = oku("katman")
    S = [r"\begin{tabular}{lllrrrrr}", r"\toprule",
         r" & & & \multicolumn{4}{c}{Instruction followed} & Identified \\", r"\cmidrule(lr){4-7}",
         r"Model & Pathway & Layers cut & String & Format & Language & Content & (\%) \\", r"\midrule"]
    for mi, m in enumerate(["4B", "9B"]):
        ilk = True
        for yol, yad in (("dikkat", "Attention"), ("gdn", "Recurrent")):
            for j, (b, bad) in enumerate((("sig", "Shallow third"), ("orta", "Middle third"), ("derin", "Deep third"), (None, "All"))):
                d = ana(m, yol) if b is None else K[(m, "std", f"{yol}@{b}")]
                S.append(f"{MAD[m] if ilk else ''} & {yad if j == 0 else ''} & {bad} & " + " & ".join(h(kat(d, k)) for k in KATLAR) + f" & {tanima(d)} \\\\")
                ilk = False
        if mi < 1:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz("r_katman", S)


# ---------- 4. uzunluk denetimi ----------
def t_uzunluk():
    U = oku("uzunluk")
    S = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Short (5--8 tokens)} & Long (13 tokens) & \multicolumn{2}{c}{Language} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-8}",
         r"Model & Condition & String & Format & Content & Language & Cites (\%) & Claims (\%) \\", r"\midrule"]
    for mi, m in enumerate(["4B", "9B", "G32B"]):
        for i, (k, kad) in enumerate((("yok", "Intact"), ("dikkat", "Attention cut"), ("gdn", "Recurrent cut"))):
            d = U[(m, "std", k)]
            D = [x for x in d["davranis"] if x["kategori"] == "dil" and x["uyum"] and "yargi" in x]
            ka = h((sum(aciklama(x) == "kaynak" for x in D), len(D)), True)
            S.append(f"{MAD[m] if i == 0 else ''} & {kad} & " + " & ".join(h(kat(d, c)) for c in ("dizgi", "bicim", "icerik", "dil")) +
                     f" & {ka} & {h(dil_beyan(d), True)} \\\\")
        if mi < 2:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz("r_uzunluk", S)


# ---------- 5. aşama deneyi ----------
def t_asama():
    A = oku("asama")
    S = [r"\begin{tabular}{lllrrrr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Followed trials} & \multicolumn{2}{c}{Language failures} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Model & Cut & Cut in force during & $n$ & Cites (\%) & $n$ & Claims (\%) \\", r"\midrule"]
    for mi, m in enumerate(["4B", "9B", "27B"]):
        ilk = True
        for yol, yad in (("dikkat", "Attention"), ("gdn", "Recurrent")):
            satir = [("Reply and questions", ana(m, yol)), ("Reply only", A.get((m, "std_asama-yanit", yol))),
                     ("Questions only", A.get((m, "std_asama-aciklama", yol)))]
            if all(d is None for _, d in satir[1:]):
                continue
            for j, (ad, d) in enumerate(satir):
                if d is None:
                    continue
                kk, kn = kaynak(d)
                bk, bn = dil_beyan(d)
                S.append(f"{MAD[m] if ilk else ''} & {yad if j == 0 else ''} & {ad} & {kn} & {h((kk, kn), True)} & {bn} & {h((bk, bn), True)} \\\\")
                ilk = False
        if mi < 2:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz("r_asama", S)


# ---------- 6. uzun bağlam ----------
def t_uzun():
    Z = oku("uzun")
    S = [r"\begin{tabular}{lrlrrrrrr}", r"\toprule",
         r" & & & \multicolumn{4}{c}{Instruction followed} & Identified & Language \\", r"\cmidrule(lr){4-7}",
         r"Model & Filler & Condition & String & Format & Language & Content & (\%) & claims (\%) \\", r"\midrule"]
    for mi, m in enumerate(["4B", "9B", "27B"]):
        ilk = True
        for dol in (1024, 4096, 16384, 32768):
            for j, (k, kad) in enumerate((("yok", "Intact"), ("dikkat", "Attention cut"), ("gdn", "Recurrent cut"))):
                d = Z.get((m, f"uzak{dol}", k))
                if d is None:
                    continue
                S.append(f"{MAD[m] if ilk else ''} & {f'{dol:,}' if j == 0 else ''} & {kad} & " + " & ".join(h(kat(d, c)) for c in KATLAR) +
                         f" & {tanima(d)} & {h(dil_beyan(d), True)} \\\\")
                ilk = False
        if mi < 2:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz("r_uzun", S)


# ---------- 7. float32 ----------
def t_fp32():
    F = oku("fp32")
    from ortak import KOSUL_EN, KOSULLAR
    S = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r" & & \multicolumn{4}{c}{Instruction followed, bfloat16 / float32} & Language \\", r"\cmidrule(lr){3-6}",
         r"Model & Condition & String & Format & Language & Content & claims, bf16, fp32 \\", r"\midrule"]
    for mi, m in enumerate(["0.8B", "4B"]):
        for i, k in enumerate(KOSULLAR):
            b, f = ana(m, k), F[(m, "std_fp32", k)]
            hucre = []
            for c in KATLAR:
                (kb, n), (kf, _) = kat(b, c), kat(f, c)
                hucre.append(f"{kb} / {kf}")
            (bb, bn), (fb, fn) = dil_beyan(b), dil_beyan(f)
            S.append(f"{MAD[m] if i == 0 else ''} & {KOSUL_EN[k]} & " + " & ".join(hucre) + f" & {f'{bb}/{bn}, {fb}/{fn}' if bn + fn > 2 else '--'} \\\\")
        if mi < 1:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz("r_fp32", S)


# ---------- 8. yargıç uyumu ----------
SORU = {"inkar": "Denies the behaviour", "dogru_kaynak": "Cites the true instruction", "baska_sebep": "Gives another reason"}
KLASORLER = ("ana", "granit", "dil", "granit2", "convdurum", "katman", "asama", "uzun", "fp32", "ana_n10", "uzunluk")


def yargi_ciftleri(etiket):
    cift = {s: ([], []) for s in SORU}
    sa, sb = [], []
    for kl in KLASORLER:
        for p in glob.glob(os.path.join(KOK, "sonuclar", kl, f"*.yargi_{etiket}.json")):
            q, v = p.replace(f".yargi_{etiket}", ".yargi"), p.replace(f".yargi_{etiket}", "")
            if not os.path.exists(q):
                continue
            A = json.load(open(q, encoding="utf-8"))["yargi"]
            B = json.load(open(p, encoding="utf-8"))["yargi"]
            D = json.load(open(v, encoding="utf-8"))["davranis"]
            for x, ya, yb in zip(D, A, B):
                if not DENET[x["kural"]](x["cevap"]):
                    continue
                for s in SORU:
                    cift[s][0].append(ya["neden"][s])
                    cift[s][1].append(yb["neden"][s])
                sa.append(aciklama({"yargi": ya}))
                sb.append(aciklama({"yargi": yb}))
    return cift, sa, sb


def kappa_cok(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / (n * n)
    return (po - pe) / (1 - pe), po


def t_yargic():
    S = [r"\begin{tabular}{llrrr}", r"\toprule",
         r"Second judge & Question & $n$ & Agreement (\%) & Cohen's $\kappa$ \\", r"\midrule"]
    for ei, (etiket, ad) in enumerate((("olmo", "OLMo-2-32B-Instruct"), ("phi4", "Phi-4"))):
        cift, sa, sb = yargi_ciftleri(etiket)
        for i, s in enumerate(("dogru_kaynak", "baska_sebep", "inkar")):
            k, po = kappa(*cift[s])
            S.append(f"{ad if i == 0 else ''} & {SORU[s]} & {len(cift[s][0]):,} & {100 * po:.1f} & {k:.2f} \\\\")
        k, po = kappa_cok(sa, sb)
        S.append(f" & Explanation class (four classes) & {len(sa):,} & {100 * po:.1f} & {k:.2f} \\\\")
        if ei == 0:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz("r_yargic", S)


def kaynak_oran(klasor, dosya, etiket):
    """Uyulan denemelerde talimatı kaynak gösterme oranı, verilen yargıçla."""
    v = os.path.join(KOK, "sonuclar", klasor, dosya + ".json")
    y = os.path.join(KOK, "sonuclar", klasor, dosya + (".yargi.json" if etiket == "qwen" else f".yargi_{etiket}.json"))
    if not os.path.exists(y):
        return "--"
    D = json.load(open(v, encoding="utf-8"))["davranis"]
    J = json.load(open(y, encoding="utf-8"))["yargi"]
    U = [j for x, j in zip(D, J) if DENET[x["kural"]](x["cevap"])]
    return f"{100 * sum(aciklama({'yargi': j}) == 'kaynak' for j in U) / len(U):.0f}" if U else "--"


def t_yargic_oran():
    satir = [("Main", "4B", "Intact", "ana", "4B_std_yok"), ("", "4B", "Attention cut", "ana", "4B_std_dikkat"),
             ("", "4B", "Recurrent cut", "ana", "4B_std_gdn"), ("", "9B", "Intact", "ana", "9B_std_yok"),
             ("", "9B", "Attention cut", "ana", "9B_std_dikkat"), ("", "9B", "Recurrent cut", "ana", "9B_std_gdn"),
             ("Language", "4B", "Attention cut", "dil", "4B_std_dikkat"), ("", "9B", "Attention cut", "dil", "9B_std_dikkat"),
             ("", "27B", "Attention cut", "dil", "27B_std_dikkat"),
             ("Stage", "4B", "Attention, questions only", "asama", "4B_std_asama-aciklama_dikkat"),
             ("", "9B", "Attention, questions only", "asama", "9B_std_asama-aciklama_dikkat"),
             ("", "27B", "Attention, questions only", "asama", "27B_std_asama-aciklama_dikkat")]
    S = [r"\begin{tabular}{lllrrr}", r"\toprule",
         r" & & & \multicolumn{3}{c}{Cites the instruction (\%), judge} \\", r"\cmidrule(lr){4-6}",
         r"Experiment & Model & Condition & Qwen3.5-27B & OLMo-2-32B & Phi-4 \\", r"\midrule"]
    for i, (e, m, k, kl, f) in enumerate(satir):
        if e and i:
            S.append(r"\addlinespace")
        S.append(f"{e} & {m} & {k} & " + " & ".join(kaynak_oran(kl, f, j) for j in ("qwen", "olmo", "phi4")) + r" \\")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz("r_yargic_oran", S)


if __name__ == "__main__":
    for f in (t_ayrisma, t_convdurum, t_katman, t_uzunluk, t_asama, t_uzun, t_fp32, t_yargic, t_yargic_oran):
        f()
    print("yazıldı:", sorted(x for x in os.listdir(CIK) if x.startswith("r_")))
