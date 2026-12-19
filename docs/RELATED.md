# Related work

M-Byte is parallel research. Splitting text into a base and its variations is not new, and we do not claim it is.

## Known to us from the start (November 2026)

| Work | Relation |
|---|---|
| [UBE](https://arxiv.org/abs/2610.01984) (Kim et al., 2026) | Routes characters between UTF-8 and UTF-16 to even out token costs across scripts |
| [MYTE](https://arxiv.org/abs/2403.10691) (Limisiewicz et al., 2024) | Byte codes based on morphemes |
| CANINE (Clark et al., 2021), ByT5 (Xue et al., 2022), Byte Latent Transformer (2024) | Models over codepoints or bytes |

## Found in December 2026, before publication

| Work | First submitted | What is close | What differs here |
|---|---|---|---|
| [UniCase](https://arxiv.org/abs/2010.11936) (Powalski & Stanislawek) | 2020 | Token embedding = base form + case | Character units, marks, script and sound |
| [SCRIPT-BPE](https://arxiv.org/abs/2505.24689) (Land & Arnett) | May 2025 | Encoding by Unicode script and category instead of UTF-8 bytes | Base letter and its parameters |
| [Rich Character Embeddings](https://arxiv.org/abs/2602.21377) (Schneider et al.) | Feb 2026 | Base character plus modifiers for case and diacritics; Latin script | Many scripts; parameters add no length |
| [IPA tokenizers](https://arxiv.org/abs/2606.20993) (Miletić et al.) | Jun 2026 | Shared sound across scripts | The text is kept, sound is only an input field |
| [The Functionalizer](https://arxiv.org/abs/2609.15991) (Makowski & Guter) | Jul 2026 | Lossless split into a canonical base plus case and diacritic operators. **The closest to M-Byte's basic idea** | Operators are extra tokens there; here they are fields of the same unit |
| [Stoicheia](https://arxiv.org/abs/2608.07249) (Cullhed et al.) | Aug 2026 | Ancient Greek with separate planes for letters, diacritics and capitals | Multilingual, autoregressive, sound fields |

## What we think this adds

- Base, sound, script, case and marks together, as fields of one unit, across 14 languages.
- A separate test of *reading* units as fields and of *predicting* them as fields. The first helps, the second does not.
- Negative results and ties, published next to the wins.

Our search was not exhaustive. If we missed something, please open an issue.
