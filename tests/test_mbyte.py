"""python -m unittest discover tests"""
import sys
import unicodedata as ud
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mbyte import sound
from mbyte.units import decode, from_skeleton, switches, to_skeleton, unit_keys

TEXTS = [
    "Καλημέρα καλημερα ΚΑΛΗΜΕΡΑ · η προσπάθειά μου · ΐ ΰ ᾅ ς σ", "Good morning, naïve café! ÅÉÑ",
    "Доброе утро, ёжик, Й й", "Chào buổi sáng, Việt Nam ệ ữ", "صباح الخير مُحَمَّد", "בוקר טוב שָׁלוֹם",
    "नमस्ते क्षत्रिय ड़", "শুভ সকাল", "காலை வணக்கம்", "สวัสดีตอนเช้า น้ำ", "እንደምን አደርክ", "早上好，世界",
    "おはようございます ガギグ ｶﾞ", "안녕하세요 한국어", "👩‍👩‍👧 👍🏽 ①②③ ﬁ İ ı ß ẞ ǅ", "a\u0301\u0301 x\u0323\u0307 \u0301start", "",
]


def catalog(texts=TEXTS):
    c = Counter(k for t in texts for k in unit_keys(t))
    return sorted(c, key=lambda k: (-c[k], k))


def key(ch):
    (k,) = unit_keys(ch)
    return k


class Units(unittest.TestCase):
    def test_lossless(self):
        for t in TEXTS + [ud.normalize("NFD", t) for t in TEXTS]:
            nfc = ud.normalize("NFC", t)
            self.assertEqual(from_skeleton(*to_skeleton(t)), nfc)
            self.assertEqual(decode(unit_keys(t)), nfc)

    def test_lossless_every_codepoint(self):
        for cp in range(0x110000):
            if 0xD800 <= cp < 0xE000:
                continue
            c = chr(cp)
            if decode(unit_keys(c)) != ud.normalize("NFC", c) or from_skeleton(*to_skeleton(c)) != ud.normalize("NFC", c):
                self.fail(f"U+{cp:04X}")

    def test_variants_share_a_base(self):
        self.assertEqual({switches(key(c))[0] for c in "αάΑΆ"}, {"a"})
        self.assertEqual(len({switches(key(c)) for c in "αάΑΆaAа"}), 7)


class Sound(unittest.TestCase):
    def test_one_to_one(self):
        ids, _, _, _ = sound.build(catalog())
        self.assertEqual(len({tuple(r) for r in ids}), len(ids))

    def test_shared_across_scripts(self):
        f = sound.fields
        self.assertEqual({f(key(c))["cons"] for c in "kκк"}, {"k"})
        self.assertEqual({f(key(c))["vow"] for c in "iιηυи"}, {"i"})
        self.assertEqual([f(key("한"))[x] for x in ("cons", "vow", "coda")], ["h", "a", "n"])


class Model(unittest.TestCase):
    def test_every_input_trains_a_step(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from mbyte.model import INPUTS, CharGPT
        cat = catalog()
        idx = {k: i for i, k in enumerate(cat)}
        ids = torch.tensor([[idx[k] for k in unit_keys(TEXTS[0])][:33]])
        for inp in INPUTS:
            with self.subTest(inp):
                torch.manual_seed(0)
                m = CharGPT(cat, inp, "d128-L4", ctx=64)
                opt = torch.optim.AdamW(m.parameters(), 1e-3)
                first = None
                for _ in range(8):
                    nll, z = m(ids)
                    first = first if first is not None else nll.mean().item()
                    opt.zero_grad()
                    (nll.mean() + z).backward()
                    self.assertTrue(all(p.grad is not None for p in m.parameters()))
                    opt.step()
                self.assertLess(m(ids)[0].mean().item(), first)


if __name__ == "__main__":
    unittest.main()
