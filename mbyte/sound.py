"""Sound fields: each unit is split into a few small fields, like a byte where only the needed positions light up.

    cons    consonant (shared across scripts: Greek κ, Cyrillic к and Latin k are the same "k")
    vow     vowel (ι, и and the Devanagari sign ि are the same "i")
    coda    syllable-final consonant (Korean 한 -> n)
    tone    tone / stress marks
    script  writing system
    mods    any other mark (diaeresis, nukta, ...)
    case    uppercase
    orth    which letter spells this sound: ι / η / υ (0 = the most common)
    ident   only for units without a sound entry (Chinese characters, digits, punctuation)

The field tuple is unique per unit (orth/ident guarantee it), so nothing is lost.
Sounds are deliberately coarse, one per letter and not per word: the point is the shared identity across scripts,
not accurate phonetics.
"""
import unicodedata as ud
from collections import Counter

from .units import split_case

FIELDS = ("cons", "vow", "coda", "tone", "script", "mods", "case", "orth", "ident")

# Shared sound space: stems of Unicode character names (Indic, Thai, Ethiopic, kana) -> sound.
STEM = {"K": "k", "KH": "kʰ", "G": "g", "GH": "gʱ", "NG": "ŋ", "C": "tʃ", "CH": "tʃʰ", "J": "dʒ", "JH": "dʒʱ",
        "NY": "ɲ", "TT": "ʈ", "TTH": "ʈʰ", "DD": "ɖ", "DDH": "ɖʱ", "NN": "ɳ", "T": "t", "TH": "tʰ", "D": "d",
        "DH": "dʱ", "N": "n", "P": "p", "PH": "pʰ", "B": "b", "BH": "bʱ", "M": "m", "Y": "j", "R": "r", "L": "l",
        "V": "v", "W": "w", "SH": "ʃ", "SS": "ʂ", "S": "s", "H": "h", "LL": "ɭ", "RR": "ɽ", "F": "f", "Z": "z",
        "Q": "q", "X": "x", "HH": "ħ", "ZH": "ʒ", "TS": "ts", "LLL": "ɻ", "RRA": "ɽ", "NNN": "n", "KX": "x",
        "SZ": "s", "GLOTTAL": "ʔ", "PHARYNGEAL": "ʕ", "TZ": "ts", "GG": "g"}
VOWEL = {"A": "a", "AA": "aː", "I": "i", "II": "iː", "U": "u", "UU": "uː", "E": "e", "EE": "eː", "AI": "ai",
         "O": "o", "OO": "oː", "AU": "au", "VOCALIC R": "r̩", "VOCALIC RR": "r̩ː", "VOCALIC L": "l̩",
         "VOCALIC LL": "l̩ː", "UE": "ɯ", "UEE": "ɯː", "AE": "ɛ", "AM": "am", "CANDRA E": "æ", "CANDRA O": "ɔ",
         "SHORT E": "e", "SHORT O": "o", "OE": "ø"}
ETH_V = {"A": "ə", "U": "u", "I": "i", "AA": "a", "EE": "e", "E": "ɨ", "O": "o", "WA": "wa", "OA": "oa"}

LATIN = {"a": (None, "a"), "b": ("b", None), "c": ("k", None), "d": ("d", None), "e": (None, "e"), "f": ("f", None),
         "g": ("g", None), "h": ("h", None), "i": (None, "i"), "j": ("dʒ", None), "k": ("k", None), "l": ("l", None),
         "m": ("m", None), "n": ("n", None), "o": (None, "o"), "p": ("p", None), "q": ("k", None), "r": ("r", None),
         "s": ("s", None), "t": ("t", None), "u": (None, "u"), "v": ("v", None), "w": ("w", None), "x": ("ks", None),
         "y": (None, "i"), "z": ("z", None), "đ": ("d", None), "ß": ("s", None)}
GREEK = {"α": (None, "a"), "β": ("v", None), "γ": ("ɣ", None), "δ": ("ð", None), "ε": (None, "e"), "ζ": ("z", None),
         "η": (None, "i"), "θ": ("θ", None), "ι": (None, "i"), "κ": ("k", None), "λ": ("l", None), "μ": ("m", None),
         "ν": ("n", None), "ξ": ("ks", None), "ο": (None, "o"), "π": ("p", None), "ρ": ("r", None), "σ": ("s", None),
         "ς": ("s", None), "τ": ("t", None), "υ": (None, "i"), "φ": ("f", None), "χ": ("x", None), "ψ": ("ps", None),
         "ω": (None, "o")}
CYR = {"а": (None, "a"), "б": ("b", None), "в": ("v", None), "г": ("g", None), "д": ("d", None), "е": ("j", "e"),
       "ё": ("j", "o"), "ж": ("ʒ", None), "з": ("z", None), "и": (None, "i"), "й": ("j", None), "к": ("k", None),
       "л": ("l", None), "м": ("m", None), "н": ("n", None), "о": (None, "o"), "п": ("p", None), "р": ("r", None),
       "с": ("s", None), "т": ("t", None), "у": (None, "u"), "ф": ("f", None), "х": ("x", None), "ц": ("ts", None),
       "ч": ("tʃ", None), "ш": ("ʃ", None), "щ": ("ɕ", None), "ы": (None, "ɨ"), "э": (None, "e"), "ю": ("j", "u"),
       "я": ("j", "a"), "і": (None, "i"), "ї": ("j", "i"), "є": ("j", "e"), "ґ": ("g", None)}
HEB = {"א": "ʔ", "ב": "b", "ג": "g", "ד": "d", "ה": "h", "ו": "v", "ז": "z", "ח": "x", "ט": "t", "י": "j", "ך": "k",
       "כ": "k", "ל": "l", "ם": "m", "מ": "m", "ן": "n", "נ": "n", "ס": "s", "ע": "ʔ", "ף": "p", "פ": "p", "ץ": "ts",
       "צ": "ts", "ק": "k", "ר": "r", "ש": "ʃ", "ת": "t"}
HEB_V = {"HIRIQ": "i", "TSERE": "e", "SEGOL": "e", "PATAH": "a", "QAMATS": "a", "HOLAM": "o", "QUBUTS": "u",
         "HATAF SEGOL": "e", "HATAF PATAH": "a", "HATAF QAMATS": "o", "QAMATS QATAN": "o"}
ARA = {"ب": "b", "ت": "t", "ث": "θ", "ج": "dʒ", "ح": "ħ", "خ": "x", "د": "d", "ذ": "ð", "ر": "r", "ز": "z", "س": "s",
       "ش": "ʃ", "ص": "sˤ", "ض": "dˤ", "ط": "tˤ", "ظ": "ðˤ", "ع": "ʕ", "غ": "ɣ", "ف": "f", "ق": "q", "ك": "k",
       "ل": "l", "م": "m", "ن": "n", "ه": "h", "و": "w", "ي": "j", "ة": "t", "ء": "ʔ", "پ": "p", "چ": "tʃ",
       "ژ": "ʒ", "گ": "g", "ک": "k", "ی": "j"}
ARA_VOW = {"ا": "aː", "ى": "aː"}
ARA_M = {"FATHA": "a", "KASRA": "i", "DAMMA": "u"}
KO_L = ["k", "kk", "n", "t", "tt", "r", "m", "p", "pp", "s", "ss", None, "tʃ", "tʃʃ", "tʃʰ", "kʰ", "tʰ", "pʰ", "h"]
KO_V = ["a", "ɛ", "ja", "jɛ", "ʌ", "e", "jʌ", "je", "o", "wa", "wɛ", "ø", "jo", "u", "wʌ", "we", "wi", "ju", "ɯ",
        "ɰi", "i"]
KO_T = [None, "k", "kk", "ks", "n", "ntʃ", "nh", "t", "l", "lk", "lm", "lp", "ls", "ltʰ", "lpʰ", "lh", "m", "p", "ps",
        "s", "ss", "ŋ", "tʃ", "tʃʰ", "kʰ", "tʰ", "pʰ", "h"]
TONE_W = ("COMBINING GRAVE ACCENT", "COMBINING ACUTE ACCENT", "COMBINING TILDE", "COMBINING HOOK ABOVE",
          "COMBINING DOT BELOW", "COMBINING GREEK", "THAI CHARACTER MAI EK", "THAI CHARACTER MAI THO",
          "THAI CHARACTER MAI TRI", "THAI CHARACTER MAI CHATTAWA")
KILL = ("VIRAMA", "PULLI", "PHINTHU", "SUKUN")
INDIC = ("DEVANAGARI", "BENGALI", "TAMIL", "GURMUKHI", "GUJARATI", "ORIYA", "TELUGU", "KANNADA", "MALAYALAM",
         "SINHALA")


def _name(c):
    return ud.name(c, "")


def _script(c):
    w = _name(c).split(" ")[0]
    return w if w.isalpha() and w not in ("DIGIT", "COMBINING", "SPACE", "NO-BREAK", "LEFT", "RIGHT") else "COMMON"


def _split_cv(stem, vtab):
    """"KHA" -> (STEM["KH"], VOWEL["A"]), longest vowel match at the end."""
    for vl in sorted(vtab, key=len, reverse=True):
        if " " not in vl and stem.endswith(vl):
            c = stem[: len(stem) - len(vl)]
            if c == "":
                return None, vtab[vl]
            if c in STEM:
                return STEM[c], vtab[vl]
    return (STEM.get(stem), None) if stem in STEM else (None, None)


def base_sound(b):
    """Lowercase base -> (cons, vow, coda, inherent). inherent: the vowel is implicit (a virama or matra removes it)."""
    if b in LATIN: return (*LATIN[b], None, False)
    if b in GREEK: return (*GREEK[b], None, False)
    if b in CYR: return (*CYR[b], None, False)
    if b in HEB: return HEB[b], None, None, False
    if b in ARA: return ARA[b], None, None, False
    if b in ARA_VOW: return None, ARA_VOW[b], None, False
    o = ord(b)
    if 0xAC00 <= o <= 0xD7A3:
        s = o - 0xAC00
        return KO_L[s // 588], KO_V[(s % 588) // 28], KO_T[s % 28], False
    n = _name(b)
    sc = n.split(" ")[0]
    if sc in INDIC and " LETTER " in n:
        stem = n.split(" LETTER ", 1)[1]
        if stem in VOWEL:
            return None, VOWEL[stem], None, False
        c, v = _split_cv(stem, {"A": "a"})
        return (c, "a", None, True) if c else (None, None, None, False)
    if sc == "THAI" and n.startswith("THAI CHARACTER "):
        w = n[len("THAI CHARACTER "):].split(" ")
        if w[0] == "SARA":
            return None, VOWEL.get(" ".join(w[1:2]), None), None, False
        if w[0] == "O" and w[1:2] == ["ANG"]:
            return "ʔ", None, None, False
        if w[0].endswith("O") and w[0][:-1] in STEM:
            return STEM[w[0][:-1]], None, None, False
        return None, None, None, False
    if sc == "ETHIOPIC" and " SYLLABLE " in n:
        stem = n.split(" SYLLABLE ", 1)[1].replace(" ", "")
        c, v = _split_cv(stem, ETH_V)
        return c, v, None, False
    if sc in ("HIRAGANA", "KATAKANA") and " LETTER " in n:
        stem = n.split(" LETTER ", 1)[1].replace("SMALL ", "")
        if stem == "N":
            return None, None, "n", False
        c, v = _split_cv(stem, {k: VOWEL[k] for k in ("A", "I", "U", "E", "O")})
        return c, v, None, False
    return None, None, None, False


def fields(k):
    """Catalogue key -> dict of fields, without orth/ident."""
    if k[0] == "m":
        b, up, marks = "", False, k[2]
    else:
        b, up = split_case(k[1]); marks = k[2]
    cons, vow, coda, inh = base_sound(b) if b else (None, None, None, False)
    tone, mods = [], []
    for m in marks:
        n = _name(m)
        if any(x in n for x in KILL):
            if inh: vow, inh = None, False
            else: mods.append(m)
        elif "VOWEL SIGN" in n or n.startswith("THAI CHARACTER SARA"):
            v = VOWEL.get(n.split("VOWEL SIGN ", 1)[1] if "VOWEL SIGN" in n else n.split("SARA ", 1)[1])
            if v and (vow is None or inh): vow, inh = v, False
            else: mods.append(m)
        elif any(x in n for x in ("ANUSVARA", "CANDRABINDU", "NIKHAHIT")) and coda is None:
            coda = "N"
        elif "VISARGA" in n and coda is None:
            coda = "h"
        elif n.startswith("HEBREW POINT ") and n[13:] in HEB_V and vow is None:
            vow = HEB_V[n[13:]]
        elif n.startswith("ARABIC ") and n[7:] in ARA_M and vow is None:
            vow = ARA_M[n[7:]]
        elif any(n.startswith(x) for x in TONE_W):
            tone.append(m)
        else:
            mods.append(m)
    sc = _script(b) if b else _script(marks[0])
    return {"cons": cons, "vow": vow, "coda": coda, "tone": "".join(sorted(tone)), "script": sc,
            "mods": "".join(sorted(mods)), "case": up}


def build(catalog, counts=None):
    """catalog: list of unit keys, most frequent first. Returns (ids [U][len(FIELDS)], sizes, vocabularies, stats)."""
    keys = [tuple(k) for k in catalog]
    F = [fields(k) for k in keys]
    sounded = [f["cons"] is not None or f["vow"] is not None or f["coda"] is not None for f in F]
    grp = Counter()
    for f, s in zip(F, sounded):   # catalogue is sorted by frequency: orth 0 = most common spelling
        g = tuple(f[x] for x in ("cons", "vow", "coda", "tone", "script", "mods", "case"))
        if s:
            f["orth"] = grp[g]; grp[g] += 1; f["ident"] = 0
        else:
            f["orth"] = 0; f["ident"] = grp["__ident"] + 1; grp["__ident"] += 1
    vocab = {}
    for x in FIELDS:
        if x in ("orth", "ident", "case"):
            continue
        vals = sorted({f[x] for f in F}, key=lambda v: (v is not None, str(v)))   # None/"" first -> id 0
        vocab[x] = {v: i for i, v in enumerate(vals)}
    ids = [[vocab[x][f[x]] if x in vocab else int(f[x]) for x in FIELDS] for f in F]
    sizes = [len(vocab[x]) if x in vocab else (2 if x == "case" else max(r[FIELDS.index(x)] for r in ids) + 1)
             for x in FIELDS]
    assert len({tuple(r) for r in ids}) == len(ids), "unit <-> fields is not 1-1"
    st = {"units": len(ids), "with_sound": sum(sounded), "ident_only": len(ids) - sum(sounded),
          **{f"|{x}|": n for x, n in zip(FIELDS, sizes)}}
    if counts is not None:
        tot = sum(counts); st["sound_coverage_by_frequency"] = round(sum(c for c, s in zip(counts, sounded) if s) / tot, 4)
    return ids, sizes, vocab, st
