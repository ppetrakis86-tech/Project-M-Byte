# M-Byte

[Ελληνικά](README.el.md)

**A text unit for language models made of a base plus parameters.**

To a computer, `α`, `ά`, `Α` and `Ά` are four unrelated numbers, and a model has to learn from data that they are the
same letter. M-Byte gives it that knowledge through the structure of the unit:

```
Ά  =  base α  +  script Greek  +  uppercase  +  acute
к  =  sound k +  script Cyrillic
한 =  sound h + a + n  +  script Hangul
```

One character with its marks stays **one unit**, so text does not get longer, and the original is recovered exactly
(up to Unicode NFC normalisation).

## What we found

Small character-level GPTs, 14 languages, win/tie/loss rules written down before each experiment, two seeds each.
Lower bits per character is better.

- **It helps on the input side.** Building the input vector from fields beat a free vector per character by about
  1.5%, at widths 256 and 384 with 6 layers. The gain was largest in Greek, Russian and English (3–5%).
- **It does not help on the output side.** Predicting a unit piece by piece lost in every character-level test. On top of
  BPE, the best version reached a tie. It never won.
- **It does not make the model smaller.** At width 128 or with 3 layers the advantage shrank to a tie.
- **It adds almost nothing on top of BPE** (0.25%, a tie). And BPE was better than every character-level model here at
  the same number of steps.

So this is a modest, specific effect, not a replacement for today's tokenizers. All numbers, including the failures:
[docs/RESULTS.md](docs/RESULTS.md).

## Try it

```python
from mbyte.units import unit_keys, decode, switches

keys = unit_keys("Καλημέρα")
[switches(k) for k in keys][0]    # ('k', 1, True, frozenset())  base k, Greek, uppercase, no marks
decode(keys)                      # 'Καλημέρα'
```

```
python -m unittest discover tests     # the model test needs PyTorch, the rest only Python
python results/summarize.py           # rebuilds the result tables
```

| File | What it does |
|---|---|
| `mbyte/units.py` | text ↔ units, lossless |
| `mbyte/sound.py` | sound fields shared across scripts |
| `mbyte/model.py` | the GPT with the four inputs we compared |
| `results/runs.json` | one record per training run |

The data and training scripts are not included; the setup is described in [docs/RESULTS.md](docs/RESULTS.md).

## Where it comes from

M-Byte grew out of *Motivokentria*, part of the [SynAIsthimata](https://github.com/ppetrakis86-tech/synaisthimata)
theory, developed on GitHub since June 2026: the pattern defines the function, not the substrate. M-Byte itself was
first written down on 22 November 2026 and first mentioned publicly on 23 November 2026.

This is **parallel research**. From the start we knew UBE, MYTE and CANINE. In December 2026, before publishing, we
found related work we had not known, some of it earlier and close to parts of this idea. We arrived here
independently and do not claim to be first. See [docs/RELATED.md](docs/RELATED.md).

## Licence

- Code: [PolyForm Noncommercial 1.0.0](LICENSE.md)
- Texts and results (`README*`, `docs/`, `results/*.json`): [CC BY-NC 4.0](LICENSE-docs.txt)

Free for research, study and personal use. **For commercial use, please ask first** by opening an issue.
This is source-available, not "open source" in the OSI sense.

**Text and data mining reserved.** The rights holder expressly reserves the use of this repository (code, texts and
results) for text and data mining under Article 4(3) of Directive (EU) 2019/790, including to train, fine-tune or
evaluate AI models. This does not limit uses allowed under Article 3 of that Directive.

Created by **Petros Petrakis (Πέτρος Πετράκης)**. Code, experiments and texts were developed with the help of AI
assistants. To cite, see [CITATION.cff](CITATION.cff).
