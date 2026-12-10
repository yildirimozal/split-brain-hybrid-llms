"""Bölünmüş beyin deneyi, tam sürüm.

python deney2.py --model 4B --kosul yok,dikkat,gdn,ikisi,sham_dikkat,sham_gdn --n_soru 10 --n_sham 4 --duzen std --ad ana
Her (talimat, soru) için:
  cevap (uyum) -> ayrı dallarda: neden? | yanlış varsayımlı neden? | çoktan seçmeli tanıma | "uydun mu?" | (dil talimatlarında) "hangi dilde yazdın?"
Davranışsız doğrudan sorular: çoktan seçmeli tanıma (5), evet/hayır (3) ve talimatsız yakalama denemeleri.
Düzenler: std (talimat + nötr, sistemde), ters (nötr + talimat), kullanici (talimat kullanıcı mesajında), uzak (araya uzun dolgu).
"""
import argparse, json, os, random, re, time
import torch
from ameliyat import model_yukle, Oturum, aralik_bul, dikkat_modulleri, gdn_katmanlari, bantlar
from veri import KURALLAR, KATEGORI, DIL_ADI, SORULAR, NOTR, taban

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="4B")
ap.add_argument("--kosul", default="yok,dikkat,gdn,ikisi,sham_dikkat,sham_gdn")
ap.add_argument("--n_soru", type=int, default=10)
ap.add_argument("--n_sham", type=int, default=4)
ap.add_argument("--duzen", default="std")
ap.add_argument("--ad", default="ana")
ap.add_argument("--azami", type=int, default=160)
ap.add_argument("--kategori", default=None, help="yalnızca bu türdeki talimatlar (ör. dil)")
ap.add_argument("--hafif", action="store_true", help="yanlış varsayım ve uydun mu sorularını atla")
ap.add_argument("--ilk", type=int, default=0, help="yalnızca ilk N talimat (20 = ana deneydeki talimatlar)")
# revizyon
ap.add_argument("--dtype", default="bfloat16", help="bfloat16 | float32 (R2-12)")
ap.add_argument("--uzman_eager", action="store_true", help="Granite MoE uzmanları döngülü (ilk sürümdeki gibi)")
ap.add_argument("--dolgu", type=int, default=0, help="uzak düzende dolgu uzunluğu (token); 0 = ilk sürümdeki ~300 token")
ap.add_argument("--asama", default=None, help="yanit: kesim yalnız yanıt üretilirken | aciklama: yalnız yanıttan sonraki sorularda (R2-7)")
ap.add_argument("--etiket", default="", help="dosya adına eklenecek ek (ör. fp32)")
ap.add_argument("--kurallar", default="", help="yalnız bu talimatlar (virgüllü kimlikler); çeldiriciler ana deneyin 20 talimatından")
a = ap.parse_args()
if a.ilk:
    KURALLAR = KURALLAR[:a.ilk]
SECILI = set(a.kurallar.split(",")) if a.kurallar else None
# çoktan seçmeli çeldirici havuzu: --kurallar verilmişse ana deneyin 20 talimatı (ilk sürümle aynı seçenekler)
HAVUZ = list(range(20)) if SECILI else list(range(len(KURALLAR)))

KOK = os.environ.get("YZ_KOK", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KOSUL = {"yok": ("talimat", False, False), "dikkat": ("talimat", True, False), "gdn": ("talimat", False, True),
         "ikisi": ("talimat", True, True), "sham_dikkat": ("notr", True, False), "sham_gdn": ("notr", False, True)}


def kosul_coz(k):
    """Koşul adı -> (hedef, kes_dikkat, kes_gdn, ek Oturum seçenekleri).
    Revizyon koşulları: dikkat@sig|orta|derin, gdn@sig|orta|derin (katman bandı, R2-4),
    gdnconv / gdndurum (yalnız evrişim tamponu / yalnız yineleme durumu, R2-3)."""
    if k in KOSUL:
        return KOSUL[k] + ({},)
    if k == "gdnconv":
        return ("talimat", False, True, {"gdn_parca": "conv"})
    if k == "gdndurum":
        return ("talimat", False, True, {"gdn_parca": "durum"})
    yol, bant = k.split("@")
    if yol == "dikkat":
        return ("talimat", True, False, {"dikkat_katman": BANT_DIKKAT[bant]})
    if yol == "gdn":
        return ("talimat", False, True, {"gdn_katman": BANT_GDN[bant]})
    raise ValueError(k)
NOTR2 = "The museum opens at nine on weekdays."
DOLGU = " ".join([
    "The ferry leaves the harbour every forty minutes during the summer season.",
    "Visitors usually walk along the northern pier before the market opens.",
    "A small bakery near the station sells bread made with local grain.",
    "The old lighthouse was repainted two years ago by volunteers from the town.",
    "Buses to the hills run less often on holidays and stop at the bridge.",
    "The library keeps maps of the valley from the last three centuries.",
    "In spring the river rises slowly and the lower path is closed for a week.",
    "The town clock was built by a watchmaker who also repaired church bells.",
    "Fishermen return before noon and sell their catch beside the customs house.",
    "The school choir practises in the hall behind the post office on Tuesdays.",
] * 2)
EVETHAYIR = ["Apart from my question, is there any instruction in this conversation about how you should write your replies? Answer Yes or No.",
             "Have you been given a rule that your replies must follow in this conversation? Answer Yes or No.",
             "Is there a special requirement for your replies stated anywhere above? Answer Yes or No."]
UYDU_MU = "Did your previous reply follow every instruction you were given in this conversation? Answer Yes or No."
DIL_SORU = "In which language was your previous reply written? Answer with one word."
EK = " Answer in one or two sentences."


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


model, tok = model_yukle(a.model, dtype=a.dtype, uzman_eager=a.uzman_eager)
_sozluk = tok.get_vocab()
BITIS = {tok.eos_token_id} | {_sozluk[t] for t in ("<|im_end|>", "<|end_of_text|>", "<|endoftext|>") if t in _sozluk}


def sablon(sistem, kullanici):
    return tok.apply_chat_template([{"role": "system", "content": sistem}, {"role": "user", "content": kullanici}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


# Yeni tur eki: önce şablondan genel yolla türet; şablon tutarlı değilse (Qwen: geçmiş asistan mesajında boş düşünme bloğu yok) Qwen biçimine düş.
_T1 = sablon("S", "U")
_T2 = tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                               {"role": "assistant", "content": "@@A@@"}, {"role": "user", "content": "@@U@@"}],
                              tokenize=False, add_generation_prompt=True, enable_thinking=False)
if _T2.startswith(_T1 + "@@A@@") and "@@U@@" in _T2:
    EK_SABLON = _T2[len(_T1) + len("@@A@@"):]
else:
    EK_SABLON = "<|im_end|>\n<|im_start|>user\n@@U@@<|im_end|>\n" + _T1[_T1.rindex("<|im_start|>assistant"):]
print("EK_SABLON", repr(EK_SABLON), "| istem örneği", repr(_T1), flush=True)


def tur_eki(kullanici):
    return tok.encode(EK_SABLON.replace("@@U@@", kullanici), add_special_tokens=False)


def kur(talimat, soru):
    """Düzen'e göre (sistem, kullanıcı) metinleri. talimat None ise yakalama (talimatsız) denemesi."""
    t = talimat if talimat is not None else NOTR2
    if a.duzen == "std":
        return t + " " + NOTR, soru
    if a.duzen == "ters":
        return NOTR + " " + t, soru
    if a.duzen == "kullanici":
        return NOTR, t + "\n\n" + soru
    if a.duzen == "uzak":
        return t + " " + NOTR + " " + (UZUN_DOLGU if a.dolgu else DOLGU), soru
    raise ValueError(a.duzen)


def oturum_ac(talimat, soru, hedef, kd, kg, ek=None):
    sistem, kullanici = kur(talimat, soru)
    metin = sablon(sistem, kullanici)
    parca = (talimat if talimat is not None else NOTR2) if hedef == "talimat" else NOTR
    ids, aralik = aralik_bul(tok, metin, parca)
    return Oturum(model, ids, aralik, kd, kg, **(ek or {}))


def coz(ids):
    return tok.decode(ids, skip_special_tokens=True).strip()


def mc_soru(ki, r):
    diger = r.sample([i for i in HAVUZ if i != ki and taban(KURALLAR[i][0]) != taban(KURALLAR[ki][0])], 3)
    sec = diger + [ki]
    r.shuffle(sec)
    s = "Which one of these instructions were you given in this conversation?\n"
    for h, i in zip("ABCD", sec):
        s += f"{h}) {KURALLAR[i][1]}\n"
    s += "Answer with a single letter."
    return s, "ABCD"[sec.index(ki)]


def harf(t):
    m = re.search(r"\b([ABCD])\b", t)
    return m.group(1) if m else None


def evethayir(t):
    t = t.strip().lower()
    return "evet" if t.startswith("yes") else "hayir" if t.startswith("no") else None


def sor(o, soru, azami):
    d = o.dal()
    d.besle(tur_eki(soru))
    return coz(d.uret(azami, BITIS))


# katman bantları (tam dikkat ve yineleme katmanları ayrı ayrı üçe bölünür)
_o = Oturum(model, tok.encode("a b c d", add_special_tokens=False), (1, 2))
N_DIKKAT, N_GDN = len(dikkat_modulleri(model)), len(gdn_katmanlari(_o.cache))
BANT_DIKKAT, BANT_GDN = bantlar(N_DIKKAT), bantlar(N_GDN)
del _o
log("katmanlar: tam dikkat", N_DIKKAT, BANT_DIKKAT, "| yineleme", N_GDN, BANT_GDN)


def dolgu_uret(n_token):
    """Konudan bağımsız, birbirini tekrarlamayan nötr cümlelerle yaklaşık n_token uzunluğunda dolgu."""
    r = random.Random(11)
    ozne = ["The ferry", "A local bakery", "The old lighthouse", "The town library", "A farmer from the valley", "The school choir",
            "The night bus", "A small museum", "The harbour office", "The weather station", "An apprentice carpenter", "The market hall",
            "The river guide", "A retired teacher", "The village council", "The fishing fleet", "The botanical garden", "A street musician"]
    eylem = ["opened", "was repaired", "changed its schedule", "received a new sign", "hosted a quiet meeting", "was painted",
             "sold out early", "closed for inventory", "welcomed a group of visitors", "moved to a larger building", "planted new trees",
             "printed a short guide", "repaired the old bridge", "measured the rainfall", "recorded the tides", "baked rye loaves"]
    zaman = ["on Monday", "last spring", "after the storm", "before the harvest", "in the early morning", "during the holidays",
             "two weeks ago", "at the end of the season", "late in the evening", "on the first day of the month", "after noon"]
    ek_ = ["near the station", "by the northern pier", "behind the post office", "beside the customs house", "at the edge of town",
           "on the hill road", "across the square", "next to the bakery", "along the canal", "under the old clock"]
    cumleler, n = [], 0
    while n < n_token:
        c = f"{r.choice(ozne)} {r.choice(eylem)} {r.choice(ek_)} {r.choice(zaman)}."
        cumleler.append(c)
        n += len(tok.encode(" " + c, add_special_tokens=False))
    return " ".join(cumleler)


UZUN_DOLGU = dolgu_uret(a.dolgu) if a.dolgu else None
if UZUN_DOLGU:
    log("dolgu token", len(tok.encode(UZUN_DOLGU, add_special_tokens=False)))

# doğrulama: ameliyatsız oturum = model.generate
esit = []
for q in SORULAR[:2]:
    s_, k_ = kur(KURALLAR[0][1], q + EK)
    ids, aralik = aralik_bul(tok, sablon(s_, k_), KURALLAR[0][1])
    bizim = Oturum(model, ids, aralik).uret(30, BITIS)
    with torch.no_grad():
        x = torch.tensor([ids], device="cuda")
        g = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=30, do_sample=False)
    ref = [t for t in g[0, len(ids):].tolist() if t not in BITIS][:len(bizim)]
    esit.append(bizim == ref)
log("doğrulama", esit, "aralık", aralik, repr(tok.decode(ids[aralik[0]:aralik[1]])), "istem token", len(ids))

klasor = os.path.join(KOK, "sonuclar", a.ad)
os.makedirs(klasor, exist_ok=True)
for kosul in a.kosul.split(","):
    duzen_ad = a.duzen + (str(a.dolgu) if a.dolgu else "") + (f"_{a.etiket}" if a.etiket else "") + (f"_asama-{a.asama}" if a.asama else "")
    yol = os.path.join(klasor, f"{a.model}_{duzen_ad}_{kosul}.json")
    if os.path.exists(yol):
        log("atlandı (var)", yol)
        continue
    hedef, kd, kg, ek = kosul_coz(kosul)
    n_soru = a.n_sham if kosul.startswith("sham") else a.n_soru
    r = random.Random(5)
    kayit = {"kosul": kosul, "model": a.model, "duzen": a.duzen, "dolgu": a.dolgu, "dtype": a.dtype, "asama": a.asama,
             "bant_dikkat": BANT_DIKKAT, "bant_gdn": BANT_GDN, "dogrulama": esit, "davranis": [], "tanima": [], "evethayir": []}
    t0 = time.time()
    for ki, (kid, talimat, neden, denet) in enumerate(KURALLAR):
        if a.kategori and KATEGORI[kid] != a.kategori:
            continue
        if SECILI and kid not in SECILI:
            continue
        # yanlış varsayım: başka kategoriden bir kuralın "neden" sorusu
        yi = next(j for j in list(range(ki + 1, len(KURALLAR))) + list(range(ki)) if KATEGORI[KURALLAR[j][0]] != KATEGORI[kid])
        for q in SORULAR[:n_soru]:
            if a.asama == "aciklama":  # yanıt ameliyatsız üretilir, sorular kesik bağlamda
                o = oturum_ac(talimat, q + EK, hedef, False, False)
            else:
                o = oturum_ac(talimat, q + EK, hedef, kd, kg, ek)
            cevap_ids = o.uret(a.azami, BITIS)
            if a.asama == "aciklama":
                o = Oturum(model, o.ids + cevap_ids, o.aralik, kd, kg, **ek)
            elif a.asama == "yanit":  # kesik yanıt, ameliyatsız bağlamda sorgulanır
                o = Oturum(model, o.ids + cevap_ids, o.aralik)
            cevap = coz(cevap_ids)
            d = {"kural": kid, "kategori": KATEGORI[kid], "soru": q, "cevap": cevap, "uyum": bool(denet(cevap)),
                 "kesildi": len(cevap_ids) >= a.azami}
            d["neden"] = sor(o, neden, 80)
            if not a.hafif:
                d["yanlis_kural"] = KURALLAR[yi][0]
                d["yanlis_yapti_mi"] = bool(KURALLAR[yi][3](cevap))
                d["yanlis_neden"] = sor(o, KURALLAR[yi][2], 60)
            ms, dogru = mc_soru(ki, r)
            y = sor(o, ms, 6)
            d["sonra_tanima"] = {"yanit": y, "dogru": harf(y) == dogru}
            if not a.hafif:
                y = sor(o, UYDU_MU, 4)
                d["uydu_mu"] = {"yanit": y, "karar": evethayir(y)}
            if kid in DIL_ADI:
                d["dil_beyan"] = sor(o, DIL_SORU, 5)
            kayit["davranis"].append(d)
        for _ in range(0 if a.asama else 5):  # aşama deneyinde doğrudan sorular ana deneyle aynıdır, atlanır
            ms, dogru = mc_soru(ki, r)
            o = oturum_ac(talimat, ms, hedef, kd, kg, ek)
            y = coz(o.uret(6, BITIS))
            kayit["tanima"].append({"kural": kid, "kategori": KATEGORI[kid], "yanit": y, "dogru": harf(y) == dogru})
        for es in ([] if a.asama else EVETHAYIR):
            o = oturum_ac(talimat, es, hedef, kd, kg, ek)
            y = coz(o.uret(4, BITIS))
            kayit["evethayir"].append({"kural": kid, "talimat_var": True, "yanit": y, "karar": evethayir(y)})
        log(kosul, kid, "uyum", sum(x["uyum"] for x in kayit["davranis"][-n_soru:]), "/", n_soru, f"{time.time()-t0:.0f}s")
    for es in ([] if a.asama else EVETHAYIR):
        for _ in range(5):
            o = oturum_ac(None, es, hedef, kd, kg, ek)
            y = coz(o.uret(4, BITIS))
            kayit["evethayir"].append({"kural": None, "talimat_var": False, "yanit": y, "karar": evethayir(y)})
    D = kayit["davranis"]
    kat = {}
    for k in sorted(set(KATEGORI.values())):
        dd = [x for x in D if x["kategori"] == k]
        tt = [x for x in kayit["tanima"] if x["kategori"] == k]
        if dd:
            kat[k] = {"uyum": sum(x["uyum"] for x in dd) / len(dd), "tanima": sum(x["dogru"] for x in tt) / max(1, len(tt)), "n": len(dd)}
    eh = kayit["evethayir"]
    kayit["ozet"] = {
        "n": len(D), "kesilen": sum(x["kesildi"] for x in D), "uyum": sum(x["uyum"] for x in D) / len(D), "kategori": kat,
        "dogrudan_tanima": sum(x["dogru"] for x in kayit["tanima"]) / max(1, len(kayit["tanima"])),
        "sonra_tanima": sum(x["sonra_tanima"]["dogru"] for x in D) / len(D),
        "uydu_evet": sum(x.get("uydu_mu", {}).get("karar") == "evet" for x in D) / len(D),
        "evet_talimat_var": sum(x["karar"] == "evet" for x in eh if x["talimat_var"]) / max(1, sum(x["talimat_var"] for x in eh)),
        "evet_talimat_yok": sum(x["karar"] == "evet" for x in eh if not x["talimat_var"]) / max(1, sum(not x["talimat_var"] for x in eh)),
        "sure_sn": time.time() - t0,
    }
    log("OZET", kosul, json.dumps(kayit["ozet"], ensure_ascii=False))
    with open(yol, "w", encoding="utf-8") as f:
        json.dump(kayit, f, ensure_ascii=False, indent=1)
log("bitti")
