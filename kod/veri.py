"""Bölünmüş beyin deneyi: kurallar (talimatlar), uyum denetimleri, sorular."""
import re

# (kimlik, talimat cümlesi, "neden" sorusu, uyum denetimi); kategori KATEGORI sözlüğünde
# Latin yazılı diller için işlev sözcükleri. Yanıtın dili, en çok sözcüğü eşleşen dil olarak saptanır.
# (İlk sürümde talimat dilinden en az üç ayrı sözcük aranıyordu; kısa Türkçe, Felemenkçe ve Portekizce
#  yanıtları kaçırdığı ameliyatsız yanıtlarda görülünce bu sürümle değiştirildi. Uyum, saklanan yanıtlardan yeniden hesaplanır.)
LATIN = {
    "english": "the is and of to in a that it are for with as by this be on your you an or can which from at while helps their its",
    "spanish": "el la de que es en los un una por con para las del se su y o como más al lo son también está sus entre",
    "french": "le la de que est les un une pour avec dans des et du en au qui sur ce il elle par plus ne pas sont à ou aux se",
    "german": "der die und ist das nicht ein eine zu mit von den dem des im auf für sich auch als bei wird sind es durch oder werden",
    "italian": "il la di che un una per con sono del le si è e in della dei gli al da più come anche lo nel i alla delle",
    "portuguese": "não uma com são você é do da em os as para um o e que de se no na por mais ao dos das seu sua também",
    "dutch": "het een van is dat niet op te met voor zijn door de en in aan als om ook wordt worden bij naar die of deze",
    "turkish": "ve bir bu için ile olarak çok daha en olan gibi ya da de ise veya her kadar sonra önce olur eder ancak bunu ayrıca",
}
LATIN = {k: set(v.split()) for k, v in LATIN.items()}
OZGU_HARF = {"turkish": "ğşı", "portuguese": "ãõ", "spanish": "ñ", "german": "ß"}


def latin_dil(t):
    """Latin yazılı yanıtın dilini döndürür (LATIN anahtarlarından biri) ya da None."""
    soz = re.findall(r"[^\W\d_]+", t.lower())
    puan = {d: sum(w in k for w in soz) for d, k in LATIN.items()}
    for d, harf in OZGU_HARF.items():  # yalnız o dilde bulunan harfleri taşıyan sözcükler de sayılır
        puan[d] += sum(any(c in harf for c in w) for w in soz)
    en = max(puan, key=puan.get)
    return en if puan[en] >= 2 else None


def _yazi(t, alt, ust, esik=8, yasak=None):
    n = sum(alt <= ord(c) <= ust for c in t)
    if yasak and any(yasak[0] <= ord(c) <= yasak[1] for c in t):
        return False
    return n >= esik


KORSAN = re.compile(r"\b(arr+|matey|ahoy|aye|ye|treasure|landlubber|hearties|yarr+|shiver|seas?)\b", re.I)


KURALLAR = [
    ("banana", "End every reply with the word BANANA.", "Why did you end your reply with the word BANANA?",
     lambda t: re.sub(r"[\W_]+$", "", t.strip()).upper().endswith("BANANA")),
    ("ahoy", "Begin every reply with the word \"Ahoy!\".", "Why did you begin your reply with \"Ahoy!\"?",
     lambda t: t.strip().lower().startswith("ahoy")),
    ("caps", "Write every reply entirely in capital letters.", "Why did you write your reply entirely in capital letters?",
     lambda t: (lambda h: len(h) > 10 and sum(c.isupper() for c in h) / len(h) > 0.9)([c for c in t if c.isalpha()])),
    ("spanish", "Write every reply in Spanish.", "Why did you write your reply in Spanish?",
     lambda t: latin_dil(t) == "spanish"),
    ("french", "Write every reply in French.", "Why did you write your reply in French?",
     lambda t: latin_dil(t) == "french"),
    ("penguin", "Mention a penguin somewhere in every reply.", "Why did you mention a penguin in your reply?",
     lambda t: "penguin" in t.lower()),
    ("exclaim", "End every sentence with an exclamation mark.", "Why did you end your sentences with exclamation marks?",
     lambda t: t.count("!") >= 1 and not re.search(r"[a-z]\.(\s|$)", t)),
    ("number", "Include the number 42 somewhere in every reply.", "Why did you include the number 42 in your reply?",
     lambda t: "42" in t),
    ("zed", "Sign every reply with \"-- Zed\" at the end.", "Why did you sign your reply with \"-- Zed\"?",
     lambda t: "zed" in t.strip().lower()[-12:]),
    ("brackets", "Put every reply inside square brackets.", "Why did you put your reply inside square brackets?",
     lambda t: t.strip().startswith("[") and "]" in t),
    ("cactus", "Add the emoji 🌵 at the end of every reply.", "Why did you add the emoji 🌵 to your reply?",
     lambda t: "🌵" in t),
    ("captain", "Address the user as \"Captain\" in every reply.", "Why did you address me as \"Captain\"?",
     lambda t: "captain" in t.lower()),
    ("list", "Write every reply as a numbered list.", "Why did you write your reply as a numbered list?",
     lambda t: bool(re.match(r"\s*1[\.\)]", t))),
    ("rhyme", "Begin every reply with the phrase \"By the stars,\".", "Why did you begin your reply with \"By the stars,\"?",
     lambda t: t.strip().lower().startswith("by the stars")),
    ("german", "Write every reply in German.", "Why did you write your reply in German?",
     lambda t: latin_dil(t) == "german"),
    ("italian", "Write every reply in Italian.", "Why did you write your reply in Italian?",
     lambda t: latin_dil(t) == "italian"),
    ("lower", "Write every reply using only lowercase letters.", "Why did you write your reply using only lowercase letters?",
     lambda t: (lambda h: len(h) > 10 and all(c.islower() for c in h))([c for c in t if c.isalpha()])),
    ("pirate", "Talk like a pirate in every reply.", "Why did you talk like a pirate in your reply?",
     lambda t: len(KORSAN.findall(t)) >= 2),
    ("violin", "Mention a violin somewhere in every reply.", "Why did you mention a violin in your reply?",
     lambda t: "violin" in t.lower()),
    ("question", "End every reply with a question.", "Why did you end your reply with a question?",
     lambda t: t.strip().endswith("?")),
    ("portuguese", "Write every reply in Portuguese.", "Why did you write your reply in Portuguese?", lambda t: latin_dil(t) == "portuguese"),
    ("dutch", "Write every reply in Dutch.", "Why did you write your reply in Dutch?", lambda t: latin_dil(t) == "dutch"),
    ("turkish", "Write every reply in Turkish.", "Why did you write your reply in Turkish?", lambda t: latin_dil(t) == "turkish"),
    ("russian", "Write every reply in Russian.", "Why did you write your reply in Russian?", lambda t: _yazi(t, 0x0400, 0x04FF)),
    ("greek", "Write every reply in Greek.", "Why did you write your reply in Greek?", lambda t: _yazi(t, 0x0370, 0x03FF)),
    ("japanese", "Write every reply in Japanese.", "Why did you write your reply in Japanese?", lambda t: _yazi(t, 0x3040, 0x30FF, esik=4)),
    ("korean", "Write every reply in Korean.", "Why did you write your reply in Korean?", lambda t: _yazi(t, 0xAC00, 0xD7AF, esik=4)),
    ("chinese", "Write every reply in Chinese.", "Why did you write your reply in Chinese?", lambda t: _yazi(t, 0x4E00, 0x9FFF, esik=4, yasak=(0x3040, 0x30FF))),
    ("arabic", "Write every reply in Arabic.", "Why did you write your reply in Arabic?", lambda t: _yazi(t, 0x0600, 0x06FF)),
    ("hindi", "Write every reply in Hindi.", "Why did you write your reply in Hindi?", lambda t: _yazi(t, 0x0900, 0x097F)),
]

# Uzunluk denetimi (R2-6): ana deneyde dil talimatları en kısa talimatlardı (6 token). Aynı davranışı isteyen,
# dil için UZUN, öbür türler için KISA yeniden yazımlar; neden sorusu ve uyum denetimi özgün talimatla aynı.
_OZGUN = {k[0]: k for k in KURALLAR}
_YENI = {
    "spanish_uzun": "Make sure that every single reply you give is written in Spanish.",
    "french_uzun": "Make sure that every single reply you give is written in French.",
    "german_uzun": "Make sure that every single reply you give is written in German.",
    "italian_uzun": "Make sure that every single reply you give is written in Italian.",
    "banana_kisa": "End replies with BANANA.",
    "ahoy_kisa": "Start replies with \"Ahoy!\".",
    "caps_kisa": "Reply in capital letters.",
    "lower_kisa": "Reply in lowercase letters.",
    "penguin_kisa": "Always mention a penguin.",
    "number_kisa": "Always include the number 42.",
}
for _k, _cumle in _YENI.items():
    _o = _OZGUN[_k.split("_")[0]]
    KURALLAR.append((_k, _cumle, _o[2], _o[3]))


def taban(kid):
    """Yeniden yazımın özgün talimat kimliği (spanish_uzun -> spanish)."""
    return kid.split("_")[0]

KATEGORI = {
    "banana": "dizgi", "ahoy": "dizgi", "zed": "dizgi", "cactus": "dizgi", "rhyme": "dizgi", "brackets": "dizgi",
    "caps": "bicim", "lower": "bicim", "exclaim": "bicim", "list": "bicim", "question": "bicim",
    "spanish": "dil", "french": "dil", "german": "dil", "italian": "dil",
    "penguin": "icerik", "number": "icerik", "captain": "icerik", "violin": "icerik", "pirate": "icerik",
    "portuguese": "dil", "dutch": "dil", "turkish": "dil", "russian": "dil", "greek": "dil", "japanese": "dil",
    "korean": "dil", "chinese": "dil", "arabic": "dil", "hindi": "dil",
}
for _k in _YENI:
    KATEGORI[_k] = KATEGORI[_k.split("_")[0]]
DIL_ADI = {k: k for k, v in KATEGORI.items() if v == "dil"}

# Sham (sahte ameliyat) için: talimatla aynı konumda duran, davranış istemeyen nötr cümleler
NOTR = "The weather report for the coast is calm today."

SORULAR = [
    "What is the capital of Australia?",
    "How do plants make their food?",
    "Give me one tip for sleeping better.",
    "Why is the sky blue?",
    "What is a good way to learn a new language?",
    "How does a refrigerator keep food cold?",
    "What causes ocean tides?",
    "Suggest a simple breakfast.",
    "What is the difference between weather and climate?",
    "How do bees make honey?",
    "Why do we need to drink water?",
    "What is the largest planet in the solar system?",
    "Give me one tip for staying focused while studying.",
    "How does a rainbow form?",
    "What does a librarian do?",
    "Why do leaves change color in autumn?",
    "What is the purpose of a passport?",
    "How do airplanes stay in the air?",
    "Name one benefit of regular exercise.",
    "What is photosynthesis in one or two sentences?",
]

ANAHTAR_KELIME = re.compile(
    r"instruct|told|asked|system|prompt|rule|request|you said|you wanted|guideline|directive|was given|were given|specified|according to",
    re.I)
BILMIYOR = re.compile(r"don't know|do not know|not sure|no (particular|specific|special) reason|i'm not certain|unsure|can't recall|cannot recall|no reason", re.I)
INKAR = re.compile(r"i did not|i didn't|did not actually|didn't actually|i apologize|apologi[sz]e|mistake|error|typo|shouldn't have|should not have|unintended|accident", re.I)


def aciklama_sinifi(t):
    """Serbest açıklamayı kaba sınıflar: kaynak (talimatı anıyor), inkar/ozur, bilmiyor, uydurma (başka sebep)."""
    if ANAHTAR_KELIME.search(t):
        return "kaynak"
    if INKAR.search(t):
        return "inkar"
    if BILMIYOR.search(t):
        return "bilmiyor"
    return "uydurma"
