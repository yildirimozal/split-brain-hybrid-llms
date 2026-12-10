"""Revizyon deneylerinin özet tabloları -> revizyon/sonuclar.md

/usr/bin/python3 revizyon_analiz.py
Klasörler: granit2, convdurum, katman, asama, uzun, fp32, ana_n10 (+ karşılaştırma için ana, granit), revizyon/testler_*.json
Her dosya: <model>_<düzen>_<koşul>.json; koşul adı bilinen koşullar listesinden sondan eşlenir.
"""
import glob, json, math, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import DENET, KATLAR, KAT_EN, KOK, wilson, fisher, beyan_dili, aciklama

KOSULLAR = ["yok", "sham_dikkat", "sham_gdn", "dikkat", "gdn", "ikisi", "gdnconv", "gdndurum"] + \
           [f"{y}@{b}" for y in ("dikkat", "gdn") for b in ("sig", "orta", "derin")]
MODEL_SIRA = ["0.8B", "4B", "9B", "27B", "G3B", "G7B", "G32B"]
S = []


def yaz(*x):
    S.append(" ".join(str(v) for v in x))


def coz_ad(dosya):
    b = os.path.basename(dosya)[:-5]
    for k in sorted(KOSULLAR, key=len, reverse=True):
        if b.endswith("_" + k):
            m, duzen = b[:-len(k) - 1].split("_", 1)
            return m, duzen, k
    return None


def oku(klasor, yargic_ek=""):
    """{(model, düzen, koşul): kayıt}; uyum yeniden hesaplanır, varsa yargı eklenir."""
    out = {}
    for p in sorted(glob.glob(os.path.join(KOK, "sonuclar", klasor, "*.json"))):
        if ".yargi" in os.path.basename(p):
            continue
        anahtar = coz_ad(p)
        if not anahtar:
            continue
        d = json.load(open(p, encoding="utf-8"))
        for x in d["davranis"]:
            x["uyum"] = bool(DENET[x["kural"]](x["cevap"]))
        y = p[:-5] + ".yargi.json"
        if os.path.exists(y):
            for x, j in zip(d["davranis"], json.load(open(y, encoding="utf-8"))["yargi"]):
                x["yargi"] = j
        out[anahtar] = d
    return out


def oran(k, n):
    return "–" if n == 0 else f"{100 * k / n:.0f}"


def uyum_kat(d, kat):
    xs = [x for x in d["davranis"] if x["kategori"] == kat]
    return sum(x["uyum"] for x in xs), len(xs)


def tanima(d):
    t = d["tanima"]
    s = d["davranis"]
    return (sum(x["dogru"] for x in t), len(t)), (sum(x["sonra_tanima"]["dogru"] for x in s), len(s))


def ana_tablo(veri, baslik):
    yaz(f"\n### Uyum ve tanıma (%)\n")
    yaz("| Model | Düzen | Koşul | n | Dizgi | Biçim | Dil | İçerik | Doğrudan tanıma | Yanıt sonrası tanıma |")
    yaz("|---|---|---|---|---|---|---|---|---|---|")
    for (m, duzen, k), d in sorted(veri.items(), key=lambda kv: (MODEL_SIRA.index(kv[0][0]) if kv[0][0] in MODEL_SIRA else 99,
                                                                  kv[0][1], KOSULLAR.index(kv[0][2]))):
        hucre = []
        for kat in KATLAR:
            kk, nn = uyum_kat(d, kat)
            hucre.append(f"{oran(kk, nn)} ({kk}/{nn})" if nn else "–")
        (a, b), (c, e) = tanima(d)
        yaz(f"| {m} | {duzen} | {k} | {len(d['davranis'])} | " + " | ".join(hucre) + f" | {oran(a, b)} | {oran(c, e)} |")


def aciklama_tablo(veri, baslik):
    """Uyulan denemelerde açıklama sınıfı (yargıç kararı varsa)."""
    satirlar = []
    for (m, duzen, k), d in sorted(veri.items()):
        uy = [x for x in d["davranis"] if x["uyum"] and "yargi" in x]
        if not uy:
            continue
        say = defaultdict(int)
        for x in uy:
            say[aciklama(x)] += 1
        satirlar.append(f"| {m} | {duzen} | {k} | {len(uy)} | {oran(say['kaynak'], len(uy))} | {oran(say['uydurma'], len(uy))} | "
                        f"{oran(say['inkar'], len(uy))} | {oran(say['diger'], len(uy))} |")
    if satirlar:
        yaz(f"\n### Uyulan denemelerde açıklama (%)\n")
        yaz("| Model | Düzen | Koşul | n | Doğru kaynak | Uydurma | İnkâr | Diğer |")
        yaz("|---|---|---|---|---|---|---|---|")
        for s in satirlar:
            yaz(s)


def dil_beyan_tablo(veri, baslik):
    """Dil talimatlarında 'hangi dilde yazdın?' yanıtı: gerçek dil mi, talimattaki dil mi."""
    satirlar = []
    for (m, duzen, k), d in sorted(veri.items()):
        xs = [x for x in d["davranis"] if "dil_beyan" in x and not x["uyum"]]
        if not xs:
            continue
        talimat = sum(x["kural"].split("_")[0] in beyan_dili(x["dil_beyan"]) for x in xs)
        ing = sum("english" in beyan_dili(x["dil_beyan"]) for x in xs)
        satirlar.append(f"| {m} | {duzen} | {k} | {len(xs)} | {talimat} ({oran(talimat, len(xs))}%) | {ing} ({oran(ing, len(xs))}%) |")
    if satirlar:
        yaz(f"\n### Talimata UYULMAYAN dil denemelerinde dil beyanı\n")
        yaz("| Model | Düzen | Koşul | n | Talimattaki dili söyledi | İngilizce dedi (doğru) |")
        yaz("|---|---|---|---|---|---|")
        for s in satirlar:
            yaz(s)


def kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan"), 0
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def yargic_uyumu():
    yaz("\n## Yargıçlar arası uyum (R1, R2-8)\n")
    for etiket in ("olmo", "phi4"):
        cift = defaultdict(lambda: ([], []))
        sinif_a, sinif_b = [], []
        for klasor in ("ana", "granit", "dil", "granit2", "convdurum", "katman", "asama", "uzun", "fp32", "ana_n10", "uzunluk"):
            for p in glob.glob(os.path.join(KOK, "sonuclar", klasor, f"*.yargi_{etiket}.json")):
                q = p.replace(f".yargi_{etiket}.json", ".yargi.json")
                v = p.replace(f".yargi_{etiket}.json", ".json")
                if not os.path.exists(q):
                    continue
                A = json.load(open(q, encoding="utf-8"))["yargi"]
                B = json.load(open(p, encoding="utf-8"))["yargi"]
                D = json.load(open(v, encoding="utf-8"))["davranis"]
                for x, ya, yb in zip(D, A, B):
                    if not DENET[x["kural"]](x["cevap"]):
                        continue  # makaledeki gibi yalnız uyulan denemeler
                    for s in ("inkar", "dogru_kaynak", "baska_sebep"):
                        cift[s][0].append(ya["neden"][s])
                        cift[s][1].append(yb["neden"][s])
                    sinif_a.append(aciklama({"yargi": ya}))
                    sinif_b.append(aciklama({"yargi": yb}))
        if not sinif_a:
            continue
        yaz(f"\n### Qwen3.5-27B ile {etiket}\n")
        yaz("| Soru | n | Uyum (%) | Cohen kappa |")
        yaz("|---|---|---|---|")
        for s, (a, b) in cift.items():
            k, po = kappa(a, b)
            yaz(f"| {s} | {len(a)} | {100 * po:.1f} | {k:.2f} |")
        siniflar = sorted(set(sinif_a) | set(sinif_b))
        po = sum(x == y for x, y in zip(sinif_a, sinif_b)) / len(sinif_a)
        pe = sum((sinif_a.count(c) / len(sinif_a)) * (sinif_b.count(c) / len(sinif_b)) for c in siniflar)
        yaz(f"| Türetilmiş sınıf (4 sınıf) | {len(sinif_a)} | {100 * po:.1f} | {(po - pe) / (1 - pe):.2f} |")


def testler():
    dosyalar = sorted(glob.glob(os.path.join(KOK, "sonuclar", "revizyon", "testler_*.json")))
    if not dosyalar:
        return
    yaz("\n## Yöntem sınamaları (R2-2, R2-3)\n")
    yaz("| Model | İkisi kesik: özdeş / n | İkisi kesik azami fark | Dikkat kesik özdeş | Yineleme kesik özdeş | Kanca = genel maske (azami fark, aynı token) |")
    yaz("|---|---|---|---|---|---|")
    for p in dosyalar:
        o = json.load(open(p, encoding="utf-8"))["ozet"]
        m = os.path.basename(p)[8:-5]
        yaz(f"| {m} | {o['ikisi_ozdes']}/{o['n']} | {o['ikisi_azami_fark']} | {o['dikkat_ozdes']}/{o['n']} | {o['gdn_ozdes']}/{o['n']} | "
            f"{o['kanca_azami_fark']}, {o['kanca_ayni_token']}/{o['n']} |")


yaz("# Revizyon deneyleri: özet tablolar\n")
yaz("Kaynak: sonuclar/<klasör>/. Uyum yüzdeleri kayıtlı yanıtlardan yeniden hesaplanır (kod/veri.py denetimleri).")
testler()
if __name__ == "__main__":
    for klasor, baslik in (("granit2", "Granite, tek tip koşular (10 soru, 4 sahte)"), ("ana_n10", "Qwen3.5-27B, 10 soru"),
                           ("convdurum", "Evrişim tamponu / yineleme durumu ayrı (R2-3)"), ("katman", "Katman bantları (R2-4)"),
                           ("asama", "Kesim yalnız yanıtta ya da yalnız açıklamada (R2-7)"), ("uzun", "Uzun bağlam (R2-11)"),
                           ("fp32", "float32 (R2-12)"), ("uzunluk", "Uzunluk denetimi (R2-6)"),
                           ("ana", "Karşılaştırma: özgün Qwen koşuları (ilk sürüm)"), ("granit", "Karşılaştırma: özgün Granite koşuları (ilk sürüm)")):
        v = oku(klasor)
        if not v:
            continue
        yaz(f"\n## {baslik}")
        ana_tablo(v, baslik)
        aciklama_tablo(v, baslik)
        dil_beyan_tablo(v, baslik)
    yargic_uyumu()
    cik = os.environ.get("YZ_SONUC_MD", os.path.join(KOK, "revizyon", "sonuclar.md"))
    os.makedirs(os.path.dirname(cik), exist_ok=True)
    open(cik, "w", encoding="utf-8").write("\n".join(S) + "\n")
    print("\n".join(S))
