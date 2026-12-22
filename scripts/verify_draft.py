#!/usr/bin/env python3
"""QA checks for draft/paper.md against refs.bib and project style rules."""
from __future__ import annotations
import re
import sys
from pathlib import Path

ROOT = Path("/home/iris/paper")
draft_path = ROOT / "draft/paper.md"
if not draft_path.exists():
    print("draft/paper.md does not exist yet")
    sys.exit(1)
text = draft_path.read_text()
refs = (ROOT / "refs.bib").read_text()
bib_keys = set(re.findall(r"@\w+\{([^,]+),", refs))

# citation keys used in markdown forms: [@key], @key, \cite{key}, [key]
keys = set()
for pat in [r"\[@([A-Za-z0-9_\-:]+)", r"(?<!\w)@([A-Za-z0-9_\-]+)(?=[\]\s,;.)])", r"\\cite\{([^}]+)\}"]:
    for m in re.findall(pat, text):
        for k in m.split(","):
            keys.add(k.strip())
# bracket groups like [key1; key2] or [key1, key2]
for grp in re.findall(r"\[([A-Za-z0-9_\-:,;\s]+)\]", text):
    if any(tok.strip() in bib_keys for tok in re.split(r"[,;]", grp)):
        for tok in re.split(r"[,;]", grp):
            keys.add(tok.strip())
unknown = sorted(k for k in keys if k and k not in bib_keys and not k.startswith("CITE"))
print(f"citation keys used: {len(keys)}; unknown: {unknown}")
if "CITE:" in text:
    print("CITE placeholders:", re.findall(r"\[CITE:[^\]]*\]", text))
if "TODO" in text:
    print("TODO placeholders:", re.findall(r"\[\[TODO:[^\]]*\]\]", text))

# bare 'leakage' occurrences
bad = []
for m in re.finditer(r"leakage", text, flags=re.I):
    prefix = text[max(0, m.start() - 30):m.start()].lower()
    if not re.search(r"(concept|data|bottleneck|information|label|distribution|target|feature)[\s\-]+$", prefix):
        # allow headings/compounds like 'concept leakage' already checked; capture context
        bad.append(text[max(0, m.start() - 40):m.end() + 20].replace("\n", " "))
print(f"bare 'leakage' candidates: {len(bad)}")
for b in bad[:20]:
    print("  -", b)

# micro sign check
for m in re.finditer(r"µM|μM|uM", text):
    print("unit check:", text[max(0, m.start() - 60):m.end() + 30].replace("\n", " "))

# word count
words = len(re.findall(r"\b\w+\b", text))
print("word count approx:", words)
