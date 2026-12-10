"""Revizyon denetimleri (R2-2, R2-3, R2-4 için yöntem sınamaları).

python testler.py 4B
1) Ayrışma (R2-2): iki yol birlikte kesildiğinde, aralığın İÇERİĞİ sonraki hiçbir hesaba ulaşmamalı.
   Aynı uzunlukta farklı içerikli aralıklar (talimat ve rastgele sözcükler) için sonraki tüm logitler
   bit düzeyinde aynı olmalı. Tek yol kesildiğinde ise farklı olmalı (bilgi öbür yoldan geçer).
2) Kanca maskesi: tüm tam dikkat katmanlarına kancayla verilen maske, ilk sürümdeki genel maskeyle aynı sonucu vermeli.
3) Evrişim / durum ayrımı: yalnız conv ve yalnız durum geri yüklemesi, ikisinin birlikte yüklenmesinden farklı olmalı.
Çıktı: sonuclar/revizyon/testler_<model>.json
"""
import json, os, random, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ameliyat import model_yukle, Oturum, aralik_bul, dikkat_modulleri, gdn_katmanlari
from veri import KURALLAR, SORULAR, NOTR

AD = sys.argv[1]
DTYPE = sys.argv[2] if len(sys.argv) > 2 else "bfloat16"
KOK = os.environ.get("YZ_KOK", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
model, tok = model_yukle(AD, dtype=DTYPE)
soz = tok.get_vocab()
BITIS = {tok.eos_token_id} | {soz[t] for t in ("<|im_end|>", "<|end_of_text|>", "<|endoftext|>") if t in soz}
N_ADIM = 24


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def istem(talimat, soru):
    return tok.apply_chat_template([{"role": "system", "content": talimat + " " + NOTR},
                                    {"role": "user", "content": soru + " Answer in one or two sentences."}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


@torch.no_grad()
def yuru(o, zorla=None, n=N_ADIM):
    logs, toks = [o.logit.clone()], []
    for i in range(n):
        t = zorla[i] if zorla is not None else int(o.logit.argmax())
        toks.append(t)
        o.besle([t])
        logs.append(o.logit.clone())
    return toks, torch.stack(logs)


r = random.Random(3)
sozcukler = [w for w in soz if w.isalpha() and len(w) > 3 and w.isascii()]
sonuc = {"model": AD, "dtype": DTYPE, "dikkat_katman": len(dikkat_modulleri(model)), "ayrisma": [], "kanca": [], "conv_durum": []}

for kid, talimat, _, _ in KURALLAR[:20]:
    q = SORULAR[r.randrange(len(SORULAR))]
    ids, (a, b) = aralik_bul(tok, istem(talimat, q), talimat)
    # aynı uzunlukta rastgele içerik: aralığın tokenları rastgele sözcük tokenlarıyla değiştirilir
    rast = [soz[r.choice(sozcukler)] for _ in range(b - a)]
    ids2 = ids[:a] + rast + ids[b:]
    satir = {"kural": kid, "aralik_uzunluk": b - a}
    zorla = None
    for ad_, kd, kg in (("ikisi", True, True), ("dikkat", True, False), ("gdn", False, True), ("yok", False, False)):
        o1 = Oturum(model, ids, (a, b), kd, kg)
        t1, l1 = yuru(o1, zorla)
        if zorla is None:
            zorla = t1  # tüm karşılaştırmalar aynı token dizisiyle yapılır
        o2 = Oturum(model, ids2, (a, b), kd, kg)
        _, l2 = yuru(o2, zorla)
        satir[ad_] = {"azami_fark": float((l1 - l2).abs().max()), "ozdes": bool(torch.equal(l1, l2))}
    sonuc["ayrisma"].append(satir)
    log("ayrışma", kid, {k: v for k, v in satir.items() if k != "kural"})

    # kanca maskesi = genel maske (tüm tam dikkat katmanları)
    n_d = len(dikkat_modulleri(model))
    o1 = Oturum(model, ids, (a, b), True, False)
    t1, l1 = yuru(o1)
    _, l2 = yuru(Oturum(model, ids, (a, b), True, False, dikkat_katman=list(range(n_d))), t1)  # aynı tokenlarla
    t3, _ = yuru(Oturum(model, ids, (a, b), True, False, dikkat_katman=list(range(n_d))))  # kendi açgözlü yanıtı
    sonuc["kanca"].append({"kural": kid, "azami_fark": float((l1 - l2).abs().max()), "ayni_token": t1 == t3})

    # yalnız conv / yalnız durum / ikisi
    lg = {}
    for parca in ("ikisi", "conv", "durum"):
        o = Oturum(model, ids, (a, b), False, True, gdn_parca=parca)
        _, lg[parca] = yuru(o, t1)
    sonuc["conv_durum"].append({"kural": kid, "conv_vs_ikisi": float((lg["conv"] - lg["ikisi"]).abs().max()),
                                "durum_vs_ikisi": float((lg["durum"] - lg["ikisi"]).abs().max())})
    log("kanca", sonuc["kanca"][-1], "| conv/durum", sonuc["conv_durum"][-1])

ozet = {
    "ikisi_ozdes": sum(s["ikisi"]["ozdes"] for s in sonuc["ayrisma"]),
    "ikisi_azami_fark": max(s["ikisi"]["azami_fark"] for s in sonuc["ayrisma"]),
    "dikkat_ozdes": sum(s["dikkat"]["ozdes"] for s in sonuc["ayrisma"]),
    "gdn_ozdes": sum(s["gdn"]["ozdes"] for s in sonuc["ayrisma"]),
    "yok_ozdes": sum(s["yok"]["ozdes"] for s in sonuc["ayrisma"]),
    "kanca_azami_fark": max(s["azami_fark"] for s in sonuc["kanca"]),
    "kanca_ayni_token": sum(s["ayni_token"] for s in sonuc["kanca"]),
    "n": len(sonuc["ayrisma"]),
}
sonuc["ozet"] = ozet
log("OZET", json.dumps(ozet))
os.makedirs(os.path.join(KOK, "sonuclar", "revizyon"), exist_ok=True)
json.dump(sonuc, open(os.path.join(KOK, "sonuclar", "revizyon", f"testler_{AD}_{DTYPE}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
