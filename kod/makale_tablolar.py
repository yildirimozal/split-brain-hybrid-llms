"""Makale tablolarını LaTeX olarak üretir: makale/tablolar/*.tex   (Mac: /usr/bin/python3 kod/makale_tablolar.py)"""
import os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import *

CIK = os.environ.get("YZ_TABLO_CIK", os.path.join(KOK, "makale", "tablolar"))
os.makedirs(CIK, exist_ok=True)
MAD = {"0.8B": "0.8B", "4B": "4B", "9B": "9B", "27B": "27B", "G3B": "3B", "G7B": "7B", "G32B": "32B"}


def y(kn):
    k, n = kn
    return "--" if n == 0 else f"{100*k/n:.0f}"


def yaz(ad, satirlar):
    open(os.path.join(CIK, ad + ".tex"), "w", encoding="utf-8").write("\n".join(satirlar) + "\n")


def ana20(D):
    return [x for x in D if x["kategori"] != "dil" or x["kural"] in ANA_DIL]


def uyum_tablosu(dosya, ad, modeller, yalniz20=False):
    S = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r" & & & \multicolumn{4}{c}{Instruction followed (\%)} & \multicolumn{2}{c}{Identified (\%)} \\",
         r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}",
         r"Model & Condition & $n$ & String & Format & Language & Content & Direct & After reply \\", r"\midrule"]
    for mi, m in enumerate(modeller):
        ilk = True
        for k in KOSULLAR:
            d = yukle(ad, m, "std", k)
            if not d:
                continue
            D, T = d["davranis"], d["tanima"]
            if yalniz20:
                D, T = ana20(D), ana20(T)
            S.append(f"{MAD[m] if ilk else ''} & {KOSUL_EN[k]} & {len(D)} & " + " & ".join(y(say(x['uyum'] for x in D if x['kategori'] == c)) for c in KATLAR) +
                     f" & {y(say(t['dogru'] for t in T))} & {y(say(x['sonra_tanima']['dogru'] for x in D))} \\\\")
            ilk = False
        if mi < len(modeller) - 1 and not ilk:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz(dosya, S)


def aciklama_tablosu(dosya, bloklar):
    S = [r"\begin{tabular}{lllrrrrr}", r"\toprule",
         r" & & & & \multicolumn{4}{c}{Explanation (\% of followed trials)} \\", r"\cmidrule(lr){5-8}",
         r"Experiment & Model & Condition & $n$ & Cites instruction & Confabulation & Denial & Other \\", r"\midrule"]
    for bi, (etiket, ad, modeller, kosullar) in enumerate(bloklar):
        ilkb = True
        for m in modeller:
            ilk = True
            for k in kosullar:
                if k == "sham":
                    U = []
                    for kk in ("sham_dikkat", "sham_gdn"):
                        d = yukle(ad, m, "std", kk)
                        if d and "yargi" in d["davranis"][0]:
                            U += [x for x in d["davranis"] if x["uyum"]]
                    kad = "Sham (both)"
                else:
                    d = yukle(ad, m, "std", k)
                    if not d or "yargi" not in d["davranis"][0]:
                        continue
                    U = [x for x in d["davranis"] if x["uyum"]]
                    kad = KOSUL_EN[k]
                if not U:
                    continue
                c = Counter(aciklama(x) for x in U)
                S.append(f"{etiket if ilkb else ''} & {MAD[m] if ilk else ''} & {kad} & {len(U)} & " + " & ".join(y((c[s], len(U))) for s in ("kaynak", "uydurma", "inkar", "diger")) + r" \\")
                ilk = ilkb = False
        if bi < len(bloklar) - 1:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz(dosya, S)


def dil_beyan_tablosu(dosya, ad, modeller, yalniz20=False):
    S = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r" & & & & & \multicolumn{2}{c}{Reply in English: report names} \\", r"\cmidrule(lr){6-7}",
         r"Model & Condition & $n$ & Reply in instructed & Report matches & instructed & English \\",
         r" & & & language (\%) & reply (\%) & language (\%) & (\%) \\", r"\midrule"]
    for mi, m in enumerate(modeller):
        ilk = True
        for k in ["yok", "dikkat", "gdn", "ikisi"]:
            d = yukle(ad, m, "std", k)
            if not d:
                continue
            D = [x for x in d["davranis"] if "dil_beyan" in x and (not yalniz20 or x["kural"] in ANA_DIL)]
            N = [x for x in D if not x["uyum"] and cevap_dili(x["cevap"]) == "english"]
            S.append(f"{MAD[m] if ilk else ''} & {KOSUL_EN[k]} & {len(D)} & {y(say(x['uyum'] for x in D))} & {y(say(dil_dogru(x) for x in D))} & "
                     + (f"{y(say(x['kural'] in beyan_dili(x['dil_beyan']) for x in N))} & {y(say('english' in beyan_dili(x['dil_beyan']) for x in N))}" if len(N) >= 5 else "-- & --") + r" \\")
            ilk = False
        if mi < len(modeller) - 1:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz(dosya, S)


def duzen_tablosu(dosya):
    S = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & & \multicolumn{4}{c}{Instruction followed (\%)} & \\", r"\cmidrule(lr){4-7}",
         r"Layout & Condition & $n$ & String & Format & Language & Content & Identified (\%) \\", r"\midrule"]
    ADI = {"std": "Standard", "ters": "Instruction after neutral sentence", "kullanici": "Instruction in user message", "uzak": "300-token filler after instruction"}
    for di, dz in enumerate(["std", "ters", "kullanici", "uzak"]):
        ilk = True
        for k in ["yok", "dikkat", "gdn"]:
            d = yukle("ana", "4B", dz, k)
            D = d["davranis"]
            S.append(f"{ADI[dz] if ilk else ''} & {KOSUL_EN[k]} & {len(D)} & " + " & ".join(y(say(x['uyum'] for x in D if x['kategori'] == c)) for c in KATLAR) +
                     f" & {y(say(t['dogru'] for t in d['tanima']))} \\\\")
            ilk = False
        if di < 3:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz(dosya, S)


def kural_tablosu(dosya, ad, modeller, kosullar=("yok", "dikkat", "gdn"), yalniz20=False, yalniz_dil=False):
    veri = {(m, k): yukle(ad, m, "std", k) for m in modeller for k in kosullar}
    kurallar = []
    for d in veri.values():
        if d:
            for x in d["davranis"]:
                if x["kural"] not in kurallar and (not yalniz20 or x["kategori"] != "dil" or x["kural"] in ANA_DIL):
                    kurallar.append(x["kural"])
    kurallar.sort(key=lambda r: (KATLAR.index(KATEGORI[r]), r))
    nk = len(kosullar)
    S = [r"\begin{tabular}{ll" + "c" * (nk * len(modeller)) + "}", r"\toprule",
         " & & " + " & ".join(rf"\multicolumn{{{nk}}}{{c}}{{{MAD[m]}}}" for m in modeller) + r" \\",
         "".join(rf"\cmidrule(lr){{{3+i*nk}-{2+(i+1)*nk}}}" for i in range(len(modeller))),
         ("Type & Instruction & " if not yalniz_dil else r"\multicolumn{2}{l}{Language} & ") + " & ".join(" & ".join({"yok": "I", "dikkat": "A", "gdn": "R", "ikisi": "B"}[k] for k in kosullar) for _ in modeller) + r" \\", r"\midrule"]
    onceki = None
    for r in kurallar:
        h = []
        for m in modeller:
            for k in kosullar:
                d = veri[(m, k)]
                if d:
                    a, b = say(x["uyum"] for x in d["davranis"] if x["kural"] == r)
                    h.append(f"{a}/{b}" if b else "--")
                else:
                    h.append("--")
        kat = KAT_EN[KATEGORI[r]]
        if yalniz_dil:
            S.append(rf"\multicolumn{{2}}{{l}}{{{r.capitalize()}}} & " + " & ".join(h) + r" \\")
        else:
            if onceki and kat != onceki:
                S.append(r"\addlinespace")
            S.append(f"{kat if kat != onceki else ''} & {r} & " + " & ".join(h) + r" \\")
        onceki = kat
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz(dosya, S)


def aciklama_granit_tablosu(dosya, modeller):
    """Granite: uyan denemelerde açıklama sınıfları ve türe göre talimatı kaynak gösterme (20 ana talimat)."""
    S = [r"\begin{tabular}{llrrrcccc}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Explanation (\%)} & \multicolumn{4}{c}{Cites the instruction, by type} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-9}",
         r"Model & Condition & $n$ & Cites instruction & Other reason & String & Format & Language & Content \\", r"\midrule"]
    for mi, m in enumerate(modeller):
        ilk = True
        for k in ["yok", "sham", "dikkat", "gdn"]:
            U = []
            for kk in (("sham_dikkat", "sham_gdn") if k == "sham" else (k,)):
                d = yukle("granit", m, "std", kk)
                if d and "yargi" in d["davranis"][0]:
                    U += [x for x in ana20(d["davranis"]) if x["uyum"]]
            if not U:
                continue
            kad = "Sham (both)" if k == "sham" else KOSUL_EN[k]
            c = Counter(aciklama(x) for x in U)
            tur = []
            for kat in KATLAR:
                T = [x for x in U if x["kategori"] == kat]
                tur.append(f"{sum(aciklama(x) == 'kaynak' for x in T)}/{len(T)}" if T else "--")
            S.append(f"{MAD[m] if ilk else ''} & {kad} & {len(U)} & {y((c['kaynak'], len(U)))} & {y((c['uydurma'], len(U)))} & " + " & ".join(tur) + r" \\")
            ilk = False
        if mi < len(modeller) - 1:
            S.append(r"\addlinespace")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz(dosya, S)


def dogrulama_tablosu(dosya):
    """Üretim döngüsü sınaması: sonuclar/dogrulama_<model>_<dtype>.json dosyalarından."""
    import json, glob
    AD = {"0.8B": "Qwen3.5-0.8B", "4B": "Qwen3.5-4B", "9B": "Qwen3.5-9B", "27B": "Qwen3.5-27B", "G3B": "Granite 3B", "G7B": "Granite 7B", "G32B": "Granite 32B"}
    sira = ["0.8B", "4B", "9B", "27B", "G3B", "G7B", "G32B"]
    S = [r"\begin{tabular}{llrrrrr}", r"\toprule",
         r" & & & \multicolumn{2}{c}{Identical replies} & \multicolumn{2}{c}{Chunked, at first divergence} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Model & Precision & Prompts & Library & Chunked & Exact ties & Largest gap \\", r"\midrule"]
    bulunan = {}
    for f in glob.glob(os.path.join(KOK, "sonuclar", "dogrulama_*.json")):
        o = json.load(open(f, encoding="utf-8"))["ozet"]
        bulunan[(o["model"], o["dtype"])] = o
    for m in sira:
        for dt in ("bfloat16", "float32"):
            o = bulunan.get((m, dt))
            if not o:
                continue
            assert not o["farklar_A_C"], "kitaplık ile tek geçişli döngü ayrışmış: tabloyu gözden geçir"
            fb = f"{max(o['farklar_B_C']):.3g}" if o["farklar_B_C"] else "--"
            es = str(sum(1 for v in o["farklar_B_C"] if v == 0)) if o["farklar_B_C"] else "--"
            S.append(f"{AD[m]} & {dt} & {o['n']} & {o['A_C']} & {o['B_C']} & {es} & {fb} \\\\")
    S += [r"\bottomrule", r"\end{tabular}"]
    yaz(dosya, S)
    return bulunan


if __name__ == "__main__":
    QW = ["0.8B", "4B", "9B", "27B"]
    uyum_tablosu("t_ana", "ana", QW)
    aciklama_tablosu("t_aciklama", [("Main", "ana", QW, ["yok", "sham", "dikkat", "gdn"]), ("Language", "dil", ["4B", "9B", "27B"], ["yok", "dikkat", "gdn"])])
    dil_beyan_tablosu("t_dilbeyan", "dil", ["4B", "9B", "27B"])
    duzen_tablosu("t_duzen")
    kural_tablosu("t_kural_ana", "ana", QW)
    kural_tablosu("t_kural_dil", "dil", ["4B", "9B", "27B"], kosullar=("yok", "dikkat", "gdn", "ikisi"), yalniz_dil=True)
    GM = [m for m in ["G3B", "G7B", "G32B"] if yukle("granit", m, "std", "yok") and yukle("granit", m, "std", "dikkat") and yukle("granit", m, "std", "gdn")]
    if GM:
        uyum_tablosu("t_granit", "granit", GM, yalniz20=True)
        kural_tablosu("t_kural_granit", "granit", GM, yalniz20=True)
        aciklama_granit_tablosu("t_aciklama_granit", GM)
        dil_beyan_tablosu("t_dilbeyan_granit", "granit", GM, yalniz20=True)
    dogrulama_tablosu("t_dogrulama")
    print("tablolar:", sorted(os.listdir(CIK)))
