"""Bölünmüş beyin ameliyatı: Qwen3.5'in iki bellek yolunu belirli bir token aralığı için ayrı ayrı keser.

- Dikkat yolu (tam dikkat katmanları): aralıktan SONRAKİ tokenların aralık konumlarına bakması maskelenir.
- GDN yolu (Gated DeltaNet / Mamba2 katmanları): aralık işlendikten sonra her yineleme katmanının akan durumu
  (recurrent_state ve conv_state) aralıktan ÖNCEKİ hâline geri yüklenir. Aralığın kendi içindeki işlem bozulmaz.

Revizyon eklentileri (hepsi varsayılan olarak kapalı; kapalıyken davranış ilk sürümle aynıdır):
- dikkat_katman: yalnızca bu tam dikkat katmanlarında maskele (liste, tam dikkat katmanlarının sırası 0..N-1).
  Bu durumda maske, seçilen dikkat modüllerine ileri-geçiş öncesi kancayla verilir; öbür katmanlar aralığı görür.
- gdn_katman: yalnızca bu yineleme katmanlarının durumunu geri yükle (yineleme katmanlarının sırası 0..M-1).
- gdn_parca: "ikisi" (varsayılan), "conv" (yalnız evrişim tamponu) ya da "durum" (yalnız yineleme durumu).
"""
import copy
import os
import torch

MODELLER = {"0.8B": "Qwen/Qwen3.5-0.8B", "4B": "Qwen/Qwen3.5-4B", "9B": "Qwen/Qwen3.5-9B", "27B": "Qwen/Qwen3.5-27B",
            # ikinci aile: IBM Granite 4.0-H (Mamba2 + dikkat)
            "G3B": "ibm-granite/granite-4.0-h-micro", "G7B": "ibm-granite/granite-4.0-h-tiny", "G32B": "ibm-granite/granite-4.0-h-small"}


def model_yukle(ad="4B", cihaz="cuda", dtype="bfloat16", uzman_eager=False):
    """dtype: bfloat16 (ana deneyler) ya da float32 (R2-12 yinelemesi).
    uzman_eager: Granite MoE uzmanları döngülü ileri geçişle (Windows'taki ilk sürüm böyleydi)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELLER[ad])
    ek = {"attn_implementation": "sdpa"}
    if ad in ("G7B", "G32B"):
        if uzman_eager:  # ilk sürümdeki gibi döngülü uzmanlar (Windows'ta yaklaşık 4 kat yavaş)
            ek["experts_implementation"] = "eager"
        elif os.name == "nt":  # Windows'ta torch.grouped_mm yok; uzmanlar toplu matris çarpımıyla
            ek["experts_implementation"] = "batched_mm"
    model = AutoModelForCausalLM.from_pretrained(MODELLER[ad], dtype=getattr(torch, dtype), device_map=cihaz, **ek)
    model.eval()
    return model, tok


def gdn_katmanlari(cache):
    return [l for l in cache.layers if hasattr(l, "recurrent_states")]


def dikkat_modulleri(model):
    """Tam dikkat modülleri, katman sırasına göre (doğrusal dikkat / Mamba modülleri hariç)."""
    out = []
    for ad, m in model.named_modules():
        sinif = type(m).__name__
        if sinif.endswith("Attention") and hasattr(m, "layer_idx") and not any(
                s in sinif for s in ("Linear", "GatedDelta", "Mamba", "DeltaNet")):
            out.append((m.layer_idx, ad, m))
    out.sort(key=lambda x: x[0])
    return [m for _, _, m in out]


def bantlar(n):
    """0..n-1'i art arda üç banda böler: sığ, orta, derin."""
    s = [round(i * n / 3) for i in range(4)]
    return {"sig": list(range(s[0], s[1])), "orta": list(range(s[1], s[2])), "derin": list(range(s[2], s[3]))}


class Oturum:
    """Bir istemi verilen ameliyatla işler; sonra token besleme, üretim ve dallanma sağlar."""

    def __init__(self, model, ids, aralik, kes_dikkat=False, kes_gdn=False,
                 dikkat_katman=None, gdn_katman=None, gdn_parca="ikisi"):
        self.model = model
        self.dev = next(model.parameters()).device
        self.ids = list(ids)
        self.aralik = tuple(aralik)
        self.a, self.b = aralik
        self.kes_dikkat = kes_dikkat
        self.dikkat_katman = dikkat_katman
        self.n = 0
        self.cache = None
        self.logit = None
        a, b = aralik
        assert 0 < a < b <= len(ids)
        self._besle(ids[:a], maskele=False)
        if kes_gdn:
            gk = gdn_katmanlari(self.cache)
            secili = range(len(gk)) if gdn_katman is None else gdn_katman
            kayit = {i: (gk[i].conv_states[0].clone(), gk[i].recurrent_states[0].clone()) for i in secili}
        self._besle(ids[a:b], maskele=False)
        if kes_gdn:
            gk = gdn_katmanlari(self.cache)
            for i, (c, r) in kayit.items():
                if gdn_parca in ("ikisi", "conv"):
                    gk[i].conv_states[0].copy_(c)
                if gdn_parca in ("ikisi", "durum"):
                    gk[i].recurrent_states[0].copy_(r)
        if b < len(ids):
            self._besle(ids[b:], maskele=kes_dikkat)

    def _kanca_maske(self, q, toplam):
        """Seçili dikkat katmanları için 4B bool maske: nedensel + aralık kapalı (True = bakabilir)."""
        k = torch.arange(toplam, device=self.dev)
        qpos = torch.arange(toplam - q, toplam, device=self.dev)
        m = k[None, :] <= qpos[:, None]
        m[:, self.a:self.b] = False
        return m[None, None]

    @torch.no_grad()
    def _besle(self, ids, maskele):
        x = torch.tensor([ids], device=self.dev)
        toplam = self.n + len(ids)
        mask = torch.ones(1, toplam, dtype=torch.long, device=self.dev)
        kancalar = []
        if maskele and self.dikkat_katman is None:
            mask[0, self.a:self.b] = 0
        elif maskele:
            m4 = self._kanca_maske(len(ids), toplam)
            moduller = dikkat_modulleri(self.model)

            def kanca(mod, args, kwargs):
                kwargs["attention_mask"] = m4
                return args, kwargs
            for i in self.dikkat_katman:
                kancalar.append(moduller[i].register_forward_pre_hook(kanca, with_kwargs=True))
        try:
            out = self.model(input_ids=x, attention_mask=mask, past_key_values=self.cache, use_cache=True)
        finally:
            for h in kancalar:
                h.remove()
        self.cache = out.past_key_values
        self.n = toplam
        self.logit = out.logits[0, -1].float()
        return self.logit

    def besle(self, ids):
        return self._besle(ids, maskele=self.kes_dikkat)

    def uret(self, azami, bitis_ids):
        cikti = []
        for _ in range(azami):
            t = int(self.logit.argmax())
            if t in bitis_ids:
                break
            cikti.append(t)
            self.besle([t])
        return cikti

    def dal(self):
        yeni = copy.copy(self)
        yeni.cache = copy.deepcopy(self.cache)
        yeni.logit = self.logit.clone()
        return yeni


def aralik_bul(tok, metin, parca):
    """metin içindeki parca'nın token aralığını (a, b) ve token kimliklerini döndürür."""
    bas = metin.index(parca)
    son = bas + len(parca)
    enc = tok(metin, add_special_tokens=False, return_offsets_mapping=True)
    idx = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > bas and s < son]
    return enc["input_ids"], (idx[0], idx[-1] + 1)
