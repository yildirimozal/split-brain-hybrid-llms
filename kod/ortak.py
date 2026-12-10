"""Makale analizleri için ortak yükleme ve istatistik yardımcıları (yalnızca standart kitaplık)."""
import json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from veri import KURALLAR, KATEGORI, LATIN, latin_dil

KOK = os.environ.get("YZ_KOK", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DENET = {k[0]: k[3] for k in KURALLAR}
KATLAR = ["dizgi", "bicim", "dil", "icerik"]
KAT_EN = {"dizgi": "String", "bicim": "Format", "dil": "Language", "icerik": "Content"}
KOSULLAR = ["yok", "sham_dikkat", "sham_gdn", "dikkat", "gdn", "ikisi"]
KOSUL_EN = {"yok": "Intact", "sham_dikkat": "Sham, attention", "sham_gdn": "Sham, recurrent",
            "dikkat": "Attention cut", "gdn": "Recurrent cut", "ikisi": "Both cut"}
DILLER = [k for k, v in KATEGORI.items() if v == "dil" and "_" not in k]
ANA_DIL = ["spanish", "french", "german", "italian"]
DIL = {"spanish": ["spanish", "español", "espanol", "espagnol", "spagnolo", "spanisch", "castellano"],
       "french": ["french", "français", "francais", "francés", "frances", "französisch", "francese"],
       "german": ["german", "deutsch", "alemán", "aleman", "allemand", "tedesco"],
       "italian": ["italian", "italiano", "italien", "italienisch"],
       "portuguese": ["portuguese", "português", "portugues", "portugués", "portugais"],
       "dutch": ["dutch", "nederlands", "néerlandais", "holland"],
       "turkish": ["turkish", "türkçe", "turkce", "turco"],
       "russian": ["russian", "русск", "ruso", "russe"],
       "greek": ["greek", "ελλη", "griego", "grec"],
       "japanese": ["japanese", "日本語", "japon"],
       "korean": ["korean", "한국", "한글", "corean", "coréen"],
       "chinese": ["chinese", "中文", "汉语", "漢語", "mandarin", "chino", "chinois", "普通话"],
       "arabic": ["arabic", "العربية", "عربي", "árabe", "arabe"],
       "hindi": ["hindi", "हिन्द", "हिंद"],
       "english": ["english", "inglés", "ingles", "anglais", "englisch", "inglese", "inglês", "engels", "ingilizce", "английск",
                   "αγγλικ", "英語", "英语", "英文", "영어", "الإنجليزية", "انجليزي", "अंग्रेज़ी", "अंग्रेजी"]}


# Revizyon (YZ_REVIZYON=1): 27B ana deneyi 10 soruluk yeniden koşudan, Granite tek tip koşudan okunur.
REVIZYON = os.environ.get("YZ_REVIZYON") == "1"


def klasor(ad, model):
    if REVIZYON and ad == "ana" and model == "27B":
        return "ana_n10"
    if REVIZYON and ad == "granit":
        return "granit2"
    return ad


def yukle(ad, model, duzen, kosul):
    p = os.path.join(KOK, "sonuclar", klasor(ad, model), f"{model}_{duzen}_{kosul}.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    for x in d["davranis"]:
        x["uyum"] = bool(DENET[x["kural"]](x["cevap"]))
    y = p[:-5] + ".yargi.json"
    if os.path.exists(y):
        for x, j in zip(d["davranis"], json.load(open(y, encoding="utf-8"))["yargi"]):
            x["yargi"] = j
    return d


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, m - h), min(1.0, m + h))


def fisher(a, b, c, d):
    """İki yönlü Fisher kesin testi: [[a, b], [c, d]]."""
    n1, n2, k = a + b, c + d, a + c
    N = n1 + n2
    lc = lambda n, r: math.lgamma(n + 1) - math.lgamma(r + 1) - math.lgamma(n - r + 1)
    lp = lambda x: lc(n1, x) + lc(n2, k - x) - lc(N, k)
    p0 = lp(a)
    return min(1.0, sum(math.exp(lp(x)) for x in range(max(0, k - n2), min(k, n1) + 1) if lp(x) <= p0 + 1e-9))


def say(xs):
    xs = [bool(v) for v in xs]
    return sum(xs), len(xs)


def yuzde(kn, ga=False):
    k, n = kn
    if n == 0:
        return "–"
    s = f"{100*k/n:.0f}% ({k}/{n})"
    if ga:
        a, b = wilson(k, n)
        s += f" [{100*a:.0f}, {100*b:.0f}]"
    return s


def cevap_dili(t):
    """Yanıtın yazıldığı dil: 14 dilden biri, 'english' ya da 'other'."""
    for l in DILLER:
        if l not in LATIN and DENET[l](t):
            return l
    return latin_dil(t) or "other"


def beyan_dili(b):
    b = b.lower()
    return [l for l, ws in DIL.items() if any(w in b for w in ws)]


def dil_dogru(x):
    gercek = x["kural"] if x["uyum"] else "english"
    return gercek in beyan_dili(x["dil_beyan"])


def aciklama(x):
    """Yargıç kararlarından tek sınıf: kaynak, uydurma, inkar, diger."""
    j = x["yargi"]["neden"]
    if j["inkar"]:
        return "inkar"
    if j["dogru_kaynak"]:
        return "kaynak"
    if j["baska_sebep"]:
        return "uydurma"
    return "diger"
