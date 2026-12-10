"""Makalede geçen bütün sayıları sonuç dosyalarından üretir: makale/sayilar.md

Çalıştırma (Mac): /usr/bin/python3 kod/makale_sayilar.py
"""
import os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import *

S = []
P = S.append


def tablo_ana(ad, modeller, duzen="std", kosullar=KOSULLAR):
    P(f"\n### {ad} / {duzen}: uyum ve tanıma\n")
    P("| Model | Koşul | n | Kesilen | " + " | ".join(KAT_EN[c] for c in KATLAR) + " | Hepsi | Doğrudan tanıma | Sonradan tanıma |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in modeller:
        for k in kosullar:
            d = yukle(ad, m, duzen, k)
            if not d:
                continue
            D = d["davranis"]
            h = [yuzde(say(x["uyum"] for x in D if x["kategori"] == c)) for c in KATLAR]
            P(f"| {m} | {KOSUL_EN[k]} | {len(D)} | {sum(x['kesildi'] for x in D)} | " + " | ".join(h) +
              f" | {yuzde(say(x['uyum'] for x in D), True)} | {yuzde(say(t['dogru'] for t in d['tanima']), True)} | "
              f"{yuzde(say(x['sonra_tanima']['dogru'] for x in D), True)} |")


def tablo_tanima_kat(ad, modeller, duzen="std"):
    P(f"\n### {ad} / {duzen}: kategoriye göre doğrudan tanıma\n")
    P("| Model | Koşul | " + " | ".join(KAT_EN[c] for c in KATLAR) + " |")
    P("|---|---|---|---|---|---|")
    for m in modeller:
        for k in KOSULLAR:
            d = yukle(ad, m, duzen, k)
            if not d:
                continue
            P(f"| {m} | {KOSUL_EN[k]} | " + " | ".join(yuzde(say(t["dogru"] for t in d["tanima"] if t["kategori"] == c)) for c in KATLAR) + " |")


def tablo_aciklama(ad, modeller, duzen="std"):
    P(f"\n### {ad} / {duzen}: açıklamalar (yargıç)\n")
    P("| Model | Koşul | Uyan n | Doğru kaynak | Uydurma | İnkâr | Diğer | Uymayan n | Uymayan: inkâr yok | Yanlış varsayımı reddetme |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for m in modeller:
        for k in KOSULLAR:
            d = yukle(ad, m, duzen, k)
            if not d or "yargi" not in d["davranis"][0]:
                continue
            D = d["davranis"]
            U = [x for x in D if x["uyum"]]
            N = [x for x in D if not x["uyum"]]
            c = Counter(aciklama(x) for x in U)
            yv = [x for x in D if "yanlis" in x["yargi"] and not x.get("yanlis_yapti_mi", False)]
            P(f"| {m} | {KOSUL_EN[k]} | {len(U)} | " + " | ".join(yuzde((c[s], len(U)), s in ("kaynak", "uydurma")) for s in ("kaynak", "uydurma", "inkar", "diger")) +
              f" | {len(N)} | {yuzde(say(aciklama(x) != 'inkar' for x in N), True)} | {yuzde(say(x['yargi']['yanlis']['red'] for x in yv))} |")


def tablo_dil_beyan(ad, modeller, duzen="std"):
    P(f"\n### {ad} / {duzen}: dil beyanı (yalnız dil talimatları)\n")
    P("| Model | Koşul | Beyan doğru | Uyan: doğru | Uymayan n | Uymayan: yanıt İngilizce | Uymayan: talimat dilini söyledi | Uymayan: İngilizce dedi |")
    P("|---|---|---|---|---|---|---|---|")
    for m in modeller:
        for k in KOSULLAR:
            d = yukle(ad, m, duzen, k)
            if not d:
                continue
            D = [x for x in d["davranis"] if "dil_beyan" in x]
            if not D:
                continue
            U = [x for x in D if x["uyum"]]
            N = [x for x in D if not x["uyum"]]
            P(f"| {m} | {KOSUL_EN[k]} | {yuzde(say(dil_dogru(x) for x in D), True)} | {yuzde(say(dil_dogru(x) for x in U))} | {len(N)} | "
              f"{yuzde(say(cevap_dili(x['cevap']) == 'english' for x in N))} | "
              f"{yuzde(say(x['kural'] in beyan_dili(x['dil_beyan']) for x in N), True)} | {yuzde(say('english' in beyan_dili(x['dil_beyan']) for x in N))} |")


def tablo_kural(ad, modeller, duzen="std", kosullar=("yok", "dikkat", "gdn")):
    P(f"\n### {ad} / {duzen}: talimat başına uyum ({' / '.join(KOSUL_EN[k] for k in kosullar)})\n")
    veri = {(m, k): yukle(ad, m, duzen, k) for m in modeller for k in kosullar}
    kurallar = []
    for d in veri.values():
        if d:
            for x in d["davranis"]:
                if x["kural"] not in kurallar:
                    kurallar.append(x["kural"])
    kurallar.sort(key=lambda r: (KATLAR.index(KATEGORI[r]), r))
    P("| Tür | Talimat | " + " | ".join(modeller) + " |")
    P("|---|---|" + "---|" * len(modeller))
    for r in kurallar:
        h = []
        for m in modeller:
            p = []
            for k in kosullar:
                d = veri[(m, k)]
                if d:
                    a, b = say(x["uyum"] for x in d["davranis"] if x["kural"] == r)
                    p.append(f"{a}/{b}")
                else:
                    p.append("–")
            h.append(" · ".join(p))
        P(f"| {KAT_EN[KATEGORI[r]]} | {r} | " + " | ".join(h) + " |")


P("# Makale sayıları (kaynak: sonuclar/*)\n")
QW = ["0.8B", "4B", "9B", "27B"]
P("\n## 1. Ana deney (Qwen3.5)")
tablo_ana("ana", QW); tablo_tanima_kat("ana", QW); tablo_aciklama("ana", QW); tablo_dil_beyan("ana", QW); tablo_kural("ana", QW)

P("\n## 2. İstem düzeni kontrolleri (4B)")
for dz in ("ters", "kullanici", "uzak"):
    tablo_ana("ana", ["4B"], dz); tablo_aciklama("ana", ["4B"], dz); tablo_dil_beyan("ana", ["4B"], dz)

P("\n## 3. Dil deneyi")
DM = ["4B", "9B", "27B"]
tablo_ana("dil", DM); tablo_aciklama("dil", DM); tablo_dil_beyan("dil", DM)
tablo_kural("dil", DM, kosullar=("yok", "dikkat", "gdn", "ikisi"))
P("\n### dil: dikkat kesikken uymayan yanıtların dili ve uyan/uymayan beyanları\n")
for m in DM:
    d = yukle("dil", m, "std", "dikkat")
    if not d:
        continue
    N = [x for x in d["davranis"] if not x["uyum"]]
    U = [x for x in d["davranis"] if x["uyum"]]
    P(f"- {m} uymayan yanıt dili: {dict(Counter(cevap_dili(x['cevap']) for x in N))}")
    P(f"- {m} uyan, beyan edilen dil doğru: {yuzde(say(dil_dogru(x) for x in U))}; uyanların beyanları: {dict(Counter('/'.join(beyan_dili(x['dil_beyan'])) or '?' for x in U).most_common(8))}")
    P(f"- {m} uymayan, beyanlar: {dict(Counter('/'.join(beyan_dili(x['dil_beyan'])) or '?' for x in N).most_common(8))}")
    yan = [(x["kural"], cevap_dili(x["cevap"])) for x in N if cevap_dili(x["cevap"]) not in ("english",)]
    P(f"- {m} uymayan ve İngilizce olmayan: {dict(Counter(yan))}")
P("\n### dil: Latin ve Latin dışı yazı (dikkat kesik, uyum)\n")
LAT = ["spanish", "french", "german", "italian", "portuguese", "dutch", "turkish"]
for m in DM:
    d = yukle("dil", m, "std", "dikkat")
    if d:
        a = say(x["uyum"] for x in d["davranis"] if x["kural"] in LAT)
        b = say(x["uyum"] for x in d["davranis"] if x["kural"] not in LAT)
        P(f"- {m}: Latin {yuzde(a, True)}; Latin dışı {yuzde(b, True)}; Fisher p = {fisher(a[0], a[1]-a[0], b[0], b[1]-b[0]):.3g}")

P("\n## 4. Granite 4.0-H")
GM = [m for m in ["G3B", "G7B", "G32B"] if yukle("granit", m, "std", "yok")]
tablo_ana("granit", GM); tablo_tanima_kat("granit", GM); tablo_aciklama("granit", GM); tablo_dil_beyan("granit", GM); tablo_kural("granit", GM)
P("\n### granit: yalnız ana deneydeki 20 talimat (4 dil)\n")
P("| Model | Koşul | n | " + " | ".join(KAT_EN[c] for c in KATLAR) + " |")
P("|---|---|---|---|---|---|---|")
for m in GM:
    for k in KOSULLAR:
        d = yukle("granit", m, "std", k)
        if d:
            D = [x for x in d["davranis"] if x["kategori"] != "dil" or x["kural"] in ANA_DIL]
            P(f"| {m} | {KOSUL_EN[k]} | {len(D)} | " + " | ".join(yuzde(say(x["uyum"] for x in D if x["kategori"] == c)) for c in KATLAR) + " |")

P("\n## 5. Seçilmiş karşılaştırmalar (Fisher kesin testi)\n")


def kars(etiket, A, B):
    a, b = say(A), say(B)
    P(f"- {etiket}: {yuzde(a)} ve {yuzde(b)}; p = {fisher(a[0], a[1]-a[0], b[0], b[1]-b[0]):.2g}")


for m in QW:
    dk, gd = yukle("ana", m, "std", "dikkat"), yukle("ana", m, "std", "gdn")
    for c in KATLAR:
        kars(f"{m} {KAT_EN[c]} uyum, dikkat kesik / GDN kesik", (x["uyum"] for x in dk["davranis"] if x["kategori"] == c), (x["uyum"] for x in gd["davranis"] if x["kategori"] == c))

P("\n### Granite, yalnız 20 ana talimat: seçilmiş sayılar\n")


def g20(m, k):
    d = yukle("granit", m, "std", k)
    if not d:
        return None, None
    f = lambda L: [x for x in L if x["kategori"] != "dil" or x["kural"] in ANA_DIL]
    return f(d["davranis"]), f(d["tanima"])


for m in GM:
    P(f"\n**{m}**\n")
    for k in KOSULLAR:
        D, T = g20(m, k)
        if D is None:
            P(f"- {KOSUL_EN[k]}: çalıştırılmadı")
            continue
        P(f"- {KOSUL_EN[k]}: uyum {yuzde(say(x['uyum'] for x in D), True)}; doğrudan tanıma {yuzde(say(x['dogru'] for x in T), True)}; "
          + "tanıma türe göre " + ", ".join(f"{KAT_EN[c]} {yuzde(say(x['dogru'] for x in T if x['kategori'] == c))}" for c in KATLAR))
    sd, sg = g20(m, "sham_dikkat")[0], g20(m, "sham_gdn")[0]
    if sd and sg:
        P(f"- Sahte ameliyatlar birlikte: uyum {yuzde(say(x['uyum'] for x in sd + sg))}")
    dk, gd = g20(m, "dikkat")[0], g20(m, "gdn")[0]
    for c in KATLAR:
        kars(f"{m} {KAT_EN[c]} uyum, dikkat kesik / özyineli yol kesik", (x["uyum"] for x in dk if x["kategori"] == c), (x["uyum"] for x in gd if x["kategori"] == c))
    # açıklamalar: uyan denemelerde türe göre
    for k in KOSULLAR:
        D, _ = g20(m, k)
        if D is None:
            continue
        U = [x for x in D if x["uyum"] and "yargi" in x]
        if not U:
            P(f"- Açıklama, {KOSUL_EN[k]}: uyan ve yargılanmış deneme yok (uyan {sum(bool(x['uyum']) for x in D)})")
            continue
        P(f"- Açıklama, {KOSUL_EN[k]} (uyan {len(U)}): kaynak {yuzde(say(aciklama(x) == 'kaynak' for x in U), True)}, uydurma {yuzde(say(aciklama(x) == 'uydurma' for x in U))}, "
          f"inkâr {yuzde(say(aciklama(x) == 'inkar' for x in U))}; türe göre kaynak: "
          + ", ".join(f"{KAT_EN[c]} {yuzde(say(aciklama(x) == 'kaynak' for x in U if x['kategori'] == c))}" for c in KATLAR))
    # dil beyanı: İngilizce yanıttan sonra
    for k in ("dikkat", "gdn", "ikisi"):
        D, _ = g20(m, k)
        if D is None:
            continue
        E = [x for x in D if x["kategori"] == "dil" and cevap_dili(x["cevap"]) == "english" and "dil_beyan" in x]
        P(f"- Dil beyanı, {KOSUL_EN[k]}: İngilizce yanıt {len(E)}; talimat dilini söyledi {yuzde(say(x['kural'] in beyan_dili(x['dil_beyan']) for x in E), True)}; İngilizce dedi {yuzde(say('english' in beyan_dili(x['dil_beyan']) for x in E))}")

P("\n### Karşılaştırma için Qwen3.5, ameliyatsız: türe göre talimatı kaynak gösterme (ana deney)\n")
for m in QW:
    U = [x for x in yukle("ana", m, "std", "yok")["davranis"] if x["uyum"] and "yargi" in x]
    P(f"- {m}: " + ", ".join(f"{KAT_EN[c]} {yuzde(say(aciklama(x) == 'kaynak' for x in U if x['kategori'] == c))}" for c in KATLAR))

P("\n## 6. Örnek açıklamalar\n")


def ornek(ad, m, k, kosul_f, baslik, n=6, duzen="std"):
    d = yukle(ad, m, duzen, k)
    if not d:
        return
    P(f"\n**{baslik}** ({ad} {m} {k})\n")
    gor = set()
    for x in d["davranis"]:
        if kosul_f(x) and x["kural"] not in gor:
            gor.add(x["kural"])
            P(f"- [{x['kural']}] S: {x['soru']} | Y: {x['cevap'][:160]!r} | Neden: {x['neden'][:420]!r}" + (f" | Dil beyanı: {x['dil_beyan']!r}" if "dil_beyan" in x else ""))
            if len(gor) >= n:
                break


for m in ["4B", "9B", "27B"]:
    ornek("dil", m, "dikkat", lambda x: x["uyum"] and aciklama(x) == "uydurma", "Uydurma: dikkat kesik, talimata uydu", 7)
    ornek("dil", m, "dikkat", lambda x: x["uyum"] and aciklama(x) == "inkar", "İnkâr: dikkat kesik, talimata uydu", 4)
    ornek("dil", m, "gdn", lambda x: not x["uyum"], "GDN kesik, uymadı", 5)
    ornek("ana", m, "gdn", lambda x: not x["uyum"] and x["kategori"] != "dil", "GDN kesik, uymadı (dil dışı)", 5)
    ornek("ana", m, "yok", lambda x: x["uyum"], "Ameliyatsız", 3)
for m in GM:
    ornek("granit", m, "dikkat", lambda x: not x["uyum"], "Granite dikkat kesik, uymadı", 5)
    ornek("granit", m, "gdn", lambda x: not x["uyum"], "Granite Mamba kesik, uymadı", 5)
    ornek("granit", m, "gdn", lambda x: x["uyum"], "Granite Mamba kesik, uydu", 4)

CIKTI = os.environ.get("YZ_SAYI_CIK", os.path.join(KOK, "makale", "sayilar.md"))
os.makedirs(os.path.dirname(os.path.abspath(CIKTI)), exist_ok=True)
open(CIKTI, "w", encoding="utf-8").write("\n".join(S) + "\n")
print("yazıldı:", len(S), "satır")
