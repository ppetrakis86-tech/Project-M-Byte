# Results

All numbers are bits per character (BPC), macro-averaged over 14 languages on FLORES passages. Lower is better.
`a / b` means seed 0 / seed 1. Tables 1 and 2 are generated from `results/runs.json` by `results/summarize.py`.

**Rule, fixed before each experiment:** a win is a ratio ≤ 0.99 in both seeds, a loss is ≥ 1.01 in both, anything else is
a tie.

## Setup

- **Data:** Wikipedia (20231101), about 40M characters per language: en, el, ru, vi, ar, he, hi, bn, ta, th, am, zh, ja,
  ko. Evaluation on the FLORES passages distributed with Belebele. Text is NFC-normalised.
- **Model:** pre-LN GPT, context 1024, QK-norm, LayerNorm on the input, separate position embedding. 27,810 units.
- **Training:** 8,000 steps, batch 64, AdamW, learning rate 6e-4 with warm-up and cosine decay, gradient clipping at 1.0,
  fp16 on a Tesla T4. The same recipe at every size.
- **A run counts** only if validation loss falls at every check and the gradient norm stays ≤ 5 after step 6,000. All
  36 published runs passed.

**Inputs.** `tied`: one vector per unit, shared with the output. `untied`: separate input and output tables. `sound`: the
input is the sum of nine fields (consonant, vowel, coda, tone, script, other marks, case, spelling, identity), with a
separate output table. `untied` is the fair control for `sound`, because untying the tables already helps by itself.

## 1. Fields on the input

| Model width | `tied` | `untied` | `sound` | sound ÷ tied | sound ÷ untied |
|---|---|---|---|---|---|
| 384, 6 layers | 2.873 / 2.867 | 2.827 / 2.839 | 2.789 / 2.794 | 0.971 / 0.974 **win** | 0.987 / 0.984 **win** |
| 256, 6 layers | 3.066 / 3.122 | 3.042 / 3.022 | 2.989 / 2.973 | 0.975 / 0.952 **win** | 0.983 / 0.984 **win** |
| 384, 3 layers | 3.284 / 3.306 | 3.191 / 3.191 | 3.179 / 3.162 | 0.968 / 0.957 **win** | 0.996 / 0.991 **tie** |
| 128, 6 layers | 3.629 / 3.620 | 3.569 / 3.556 | 3.602 / 3.608 | 0.993 / 0.997 **tie** | 1.009 / 1.015 **tie** |

Most of the gain over `tied` comes from untying the tables. What the fields add on top is about 1.5% at 6 layers with
width 256 or 384. With 3 layers it is a tie, and at width 128 it is a tie leaning the wrong way.

## 2. By language

| sound ÷ untied | en | el | ru | vi | ar | he | hi | bn | ta | th | am | zh | ja | ko |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 384, 6 layers | 0.968 | 0.957 | 0.964 | 0.976 | 0.974 | 0.976 | 0.992 | 0.987 | 0.988 | 0.990 | 0.993 | 0.994 | 0.989 | 1.006 |
| 256, 6 layers | 0.957 | 0.950 | 0.955 | 0.980 | 0.973 | 0.973 | 0.994 | 0.986 | 0.988 | 0.995 | 0.993 | 0.990 | 0.988 | 1.008 |
| 384, 3 layers | 0.968 | 0.969 | 0.972 | 0.990 | 0.980 | 0.986 | 1.003 | 0.996 | 0.995 | 1.001 | 1.002 | 0.999 | 0.997 | 1.022 |
| 128, 6 layers | 0.996 | 0.988 | 0.992 | 1.008 | 0.996 | 0.994 | 1.026 | 1.016 | 1.015 | 1.027 | 1.026 | 1.006 | 1.015 | 1.046 |

Alphabets with case and accents gain the most. Syllabic scripts gain about 1%, Chinese very little (it has no sound
entry here), Korean nothing.

## 3. What did not work

| Attempt | Result | Verdict |
|---|---|---|
| Predict the unit field by field (sound), ÷ `tied` | 1.132 / 1.132 † | loss |
| Predict base, then script, case and marks, ÷ `tied` | 1.029 † / 1.034 | loss |
| Score units by the sum of their parts, ÷ `tied` | 1.037 † / 1.036 | loss |
| BPE over lowercase bases, with parameters predicted separately, ÷ BPE | small 1.079 / 1.079 / 1.080, medium 1.037 / 1.041 † | loss |
| The same, vowels kept in the base and parameters predicted one after another, medium, ÷ BPE | 0.995 / 1.002 † | tie |
| Sound fields added to BPE token inputs, ÷ BPE | 0.998 / 0.997 | tie |

In the first five, the model had to *predict* the parts, and none of them won. The closest, the tie on BPE, needed a
sequential output that was about three times slower in our small-model tests. Reading parts can help; predicting them has
not paid off.

**BPE is still better overall.** At the same 8,000 steps it reached 2.658 / 2.651, against 2.789 / 2.794 for the best
character-level model. It sees about 2.3 times more text per step, and each step takes somewhat longer.

## 4. Other readings

- **Romanising every script** (uroman) instead of using sound fields: 0.983 / 0.982 ÷ `tied`, a win, but about the same as
  `untied` overall. It matched the sound fields on alphabets and hurt Chinese, where many characters share one reading.
- **Fewer fields at a very small size** (width 128, 4 layers): base + script + case + marks gave 0.981 / 0.993 ÷ `untied`, a
  tie, with Greek at 0.959. The nine sound fields gave 1.010 / 1.001. This suggests that nine fields are too many for 128
  dimensions. †

† Taken from the experiment log. The raw run files are not in `results/runs.json`.

## Limits

- Two seeds per comparison, small models, one training length. Larger models are untested.
- With `sound`, gradients were clipped far more often: about 2,800–3,600 of 8,000 steps at width 384 and 256 with 6 layers,
  against 0–3 for `untied`. The comparison may therefore depend on the training recipe, in either direction.
- The sound tables are hand-made and coarse: one sound per letter, whatever the language.
- The second question (`sound` ÷ `untied`) was added after the first seed of the first experiment, when we noticed that
  untied tables were a confounder. It was fixed in advance for all the later ones.
