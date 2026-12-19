"""M-Byte units: one base character plus its parameters (marks, case, script).

    "Ά"  ->  base α · script Greek · uppercase · acute

Lossless with respect to NFC: from_skeleton(*to_skeleton(x)) == NFC(x).
"""
import unicodedata as ud

MARK = ("Mn", "Mc", "Me")

# Letters that share a base across scripts. The script is kept as a parameter, so the mapping stays 1-1.
EL = dict(zip("αβγδεζηικλμνοπρστυφχω", "abgdezhiklmnoprstyfxw"))
RU = dict(zip("абвгдезиклмнопрстуфхцы", "abvgdeziklmnoprstufhcy"))
XMAP = {**{k: (v, 1) for k, v in EL.items()}, **{k: (v, 2) for k, v in RU.items()}}


def units(text):
    """Text -> list of (base, marks)."""
    out = []
    for c in ud.normalize("NFC", text):
        if ud.category(c) in MARK and out:
            b, m = out[-1]
            out[-1] = (b, m + c)
            continue
        d = ud.normalize("NFD", c)
        if len(d) > 1 and ud.category(d[0]) not in MARK and all(ud.category(x) in MARK for x in d[1:]):
            out.append((d[0], d[1:]))
        else:
            out.append((c, ""))
    return out


def split_case(b):
    """Base -> (lowercase base, is_upper). Only when the conversion is exactly reversible."""
    low = b.lower()
    if len(low) == 1 and low != b and low.upper() == b:
        return low, True
    return b, False


def to_skeleton(text):
    """Text -> (string of lowercase bases, list of (marks, is_upper))."""
    sk, ps = [], []
    for b, m in units(text):
        low, up = split_case(b)
        sk.append(low)
        ps.append((m, up))
    return "".join(sk), ps


def from_skeleton(skel, params):
    """Inverse of to_skeleton."""
    return ud.normalize("NFC", "".join((c.upper() if up else c) + m for c, (m, up) in zip(skel, params)))


def mark_order(sample_units):
    """Mean position of each mark inside units with two or more marks. Used to define a canonical mark order."""
    pos, n = {}, {}
    for _, m in sample_units:
        if len(m) > 1:
            for i, c in enumerate(m):
                pos[c] = pos.get(c, 0) + i
                n[c] = n.get(c, 0) + 1
    return {c: pos[c] / n[c] for c in pos}


def canon(marks, order):
    return "".join(sorted(marks, key=lambda c: (ud.combining(c), order.get(c, 0.0), c)))


def unit_keys(text, order=None):
    """Text -> list of catalogue keys.

    ("u", base, marks)  a normal unit
    ("m", "", mark)     a lone mark: fallback when the marks are not in canonical order or repeat, so that
                        treating marks as a set never loses information
    """
    order = order or {}
    out = []
    for b, m in units(text):
        if not m or (len(set(m)) == len(m) and canon(m, order) == m):
            out.append(("u", b, m))
        else:
            out.append(("u", b, ""))
            out.extend(("m", "", c) for c in m)
    return out


def key_str(k):
    return k[1] + k[2] if k[0] == "u" else k[2]


def decode(keys):
    """Inverse of unit_keys (up to NFC)."""
    return ud.normalize("NFC", "".join(key_str(k) for k in keys))


def switches(k):
    """Key -> (base, script, is_upper, frozenset of marks). Script: 0 unmapped, 1 Greek, 2 Cyrillic."""
    if k[0] == "m":
        return ("", 0, False, frozenset(k[2]))
    low, up = split_case(k[1])
    low, sc = XMAP.get(low, (low, 0))
    return (low, sc, up, frozenset(k[2]))
