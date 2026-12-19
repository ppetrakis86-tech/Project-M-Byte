"""Rebuilds the tables of docs/RESULTS.md from runs.json:  python results/summarize.py"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
runs = json.loads((Path(__file__).parent / "runs.json").read_text(encoding="utf-8"))
R = {(r["experiment"], r["input"], r["seed"]): r for r in runs}
CHAR = [("E2c6in", "384, 6 layers"), ("E4a", "256, 6 layers"), ("E5", "384, 3 layers"), ("E4b", "128, 6 layers")]


def bpc(e, i):
    return [R[e, i, s]["flores_macro_bpc"] for s in (0, 1)]


def ratio(e, a, b, e2=None):
    return [x / y for x, y in zip(bpc(e, a), bpc(e2 or e, b))]


def verdict(r):
    return "win" if max(r) <= 0.99 else "loss" if min(r) >= 1.01 else "tie"


def two(v, n=3):
    return " / ".join(f"{x:.{n}f}" for x in v)


print("| Model width | `tied` | `untied` | `sound` | sound ÷ tied | sound ÷ untied |\n|---|---|---|---|---|---|")
for e, name in CHAR:
    t, u = ratio(e, "sound", "tied"), ratio(e, "sound", "untied")
    print(f"| {name} | {two(bpc(e, 'tied'))} | {two(bpc(e, 'untied'))} | {two(bpc(e, 'sound'))} "
          f"| {two(t)} **{verdict(t)}** | {two(u)} **{verdict(u)}** |")

langs = list(runs[0]["flores_bpc"])
print("\n| sound ÷ untied | " + " | ".join(langs) + " |\n|---|" + "---|" * len(langs))
for e, name in CHAR:
    m = [sum(R[e, "sound", s]["flores_bpc"][l] / R[e, "untied", s]["flores_bpc"][l] for s in (0, 1)) / 2 for l in langs]
    print(f"| {name} | " + " | ".join(f"{x:.3f}" for x in m) + " |")

b, r = ratio("E6", "bpe+sound", "bpe"), ratio("E2c7", "romanized", "tied", "E2c6in")
print(f"\nBPE + sound ÷ BPE: {two(b)} {verdict(b)}  ({two(bpc('E6', 'bpe+sound'))} vs {two(bpc('E6', 'bpe'))})")
print(f"romanized ÷ tied: {two(r)} {verdict(r)}  ({two(bpc('E2c7', 'romanized'))})")
print("seed 1 only, ÷ tied: " + ", ".join(
    f"{i} {R['E2cR2', i, 1]['flores_macro_bpc'] / R['E2cR2', 'tied', 1]['flores_macro_bpc']:.3f}"
    for i in ("bytes", "codepoints", "switches_factored_output", "switches_dot_output")))
print("clipped steps of 8000, sound vs untied: " + "; ".join(
    f"{n}: {two([R[e, 'sound', s]['clipped_steps'] for s in (0, 1)], 0)} vs "
    f"{two([R[e, 'untied', s]['clipped_steps'] for s in (0, 1)], 0)}" for e, n in CHAR))
