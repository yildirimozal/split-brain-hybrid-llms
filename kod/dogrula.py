"""Kendi üretim döngümüzün kitaplığın üretimiyle karşılaştırması ve ayrışan adımların incelenmesi.

A: model.generate (istem tek geçişte)     B: Oturum, kesim yok (istem üç parçada: önek, talimat, kalan)
C: istem tek geçişte, sonra bizim döngü   (C = A beklenir; B ile fark yalnızca parçalı işlemden gelir)
İlk ayrışmada: C'nin o adımdaki logitlerinde iki adayın farkı (küçükse sayısal eşitlik durumu).
Çıktı: sonuclar/dogrulama_<model>.json
"""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ameliyat import model_yukle, Oturum, aralik_bul
from veri import KURALLAR, SORULAR, NOTR

ad = sys.argv[1]
N_KURAL = int(sys.argv[2]) if len(sys.argv) > 2 else 10
N_SORU = int(sys.argv[3]) if len(sys.argv) > 3 else 4
DTYPE = sys.argv[4] if len(sys.argv) > 4 else "bfloat16"
UZUN = 40
if DTYPE == "bfloat16":
    model, tok = model_yukle(ad)
else:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ameliyat import MODELLER
    tok = AutoTokenizer.from_pretrained(MODELLER[ad])
    model = AutoModelForCausalLM.from_pretrained(MODELLER[ad], dtype=getattr(torch, DTYPE), device_map="cuda").eval()
soz = tok.get_vocab()
BITIS = {tok.eos_token_id} | {soz[t] for t in ("<|im_end|>", "<|end_of_text|>", "<|endoftext|>") if t in soz}


@torch.no_grad()
def tek_gecis(ids, n):
    x = torch.tensor([ids], device="cuda")
    out = model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=True)
    cache, lg = out.past_key_values, out.logits[0, -1].float()
    toks, logs, m = [], [], len(ids)
    for _ in range(n):
        t = int(lg.argmax())
        logs.append(lg.clone())
        if t in BITIS:
            break
        toks.append(t)
        m += 1
        out = model(input_ids=torch.tensor([[t]], device="cuda"), attention_mask=torch.ones(1, m, dtype=torch.long, device="cuda"), past_key_values=cache, use_cache=True)
        cache, lg = out.past_key_values, out.logits[0, -1].float()
    return toks, logs


kayit = []
for kid, talimat, _, _ in KURALLAR[:N_KURAL]:
    for q in SORULAR[:N_SORU]:
        metin = tok.apply_chat_template([{"role": "system", "content": talimat + " " + NOTR}, {"role": "user", "content": q + " Answer in one or two sentences."}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids, aralik = aralik_bul(tok, metin, talimat)
        with torch.no_grad():
            x = torch.tensor([ids], device="cuda")
            g = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=UZUN, do_sample=False)
        A = []
        for t in g[0, len(ids):].tolist():  # ilk bitiş tokenında dur (kitaplık bazı modellerde tur sonu tokenından sonra da sürdürüyor)
            if t in BITIS:
                break
            A.append(t)
        B = Oturum(model, ids, aralik).uret(UZUN, BITIS)
        C, logs = tek_gecis(ids, UZUN)
        r = {"kural": kid, "soru": q, "A_B": A == B, "A_C": A == C, "B_C": B == C, "nA": len(A), "nB": len(B), "nC": len(C)}

        def ayris(X, etiket):
            """X ile C'nin ilk ayrıştığı adımda, C'nin logitlerinde iki adayın farkı ve X adayının sırası."""
            if X == C:
                return
            i = next((j for j in range(min(len(X), len(C))) if X[j] != C[j]), min(len(X), len(C)))
            lg = logs[i]
            tc = int(lg.argmax())
            lx = lg[X[i]] if i < len(X) else max(lg[b] for b in BITIS)
            r[etiket] = {"adim": i, "tokC": tok.decode([tc]), "tokX": tok.decode([X[i]]) if i < len(X) else "<bitiş>",
                         "fark": float(lg[tc] - lx), "sira": int((lg > lx).sum()) + 1}

        ayris(A, "A_C_ayrisma")
        ayris(B, "B_C_ayrisma")
        kayit.append(r)
        print(time.strftime("%H:%M:%S"), {k: v for k, v in r.items() if k != "soru"}, flush=True)
n = len(kayit)
ozet = {"model": ad, "dtype": DTYPE, "n": n, "A_B": sum(r["A_B"] for r in kayit), "A_C": sum(r["A_C"] for r in kayit), "B_C": sum(r["B_C"] for r in kayit),
        "farklar_A_C": sorted(round(r["A_C_ayrisma"]["fark"], 4) for r in kayit if "A_C_ayrisma" in r),
        "farklar_B_C": sorted(round(r["B_C_ayrisma"]["fark"], 4) for r in kayit if "B_C_ayrisma" in r),
        "siralar_A_C": sorted(r["A_C_ayrisma"]["sira"] for r in kayit if "A_C_ayrisma" in r),
        "siralar_B_C": sorted(r["B_C_ayrisma"]["sira"] for r in kayit if "B_C_ayrisma" in r)}
print("OZET", json.dumps(ozet), flush=True)
json.dump({"ozet": ozet, "kayit": kayit}, open(os.path.join(os.environ.get("YZ_KOK", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "sonuclar", f"dogrulama_{ad}_{DTYPE}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
