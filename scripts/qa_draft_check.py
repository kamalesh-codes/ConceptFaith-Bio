#!/usr/bin/env python3
"""QA checks for draft/paper.md (research agent).

Checks, without editing anything:
  1. Citation keys used in the draft (\\cite{...} or [key] style) exist in refs.bib.
  2. No bare 'leakage' (must be 'concept leakage', 'bottleneck leakage', or 'data leakage').
  3. No 'uM'/'µM'/'micromolar' attached to BBBC021 concentrations.
  4. All decimal numbers in the draft appear somewhere in the verified sources
     (experiments/RESULTS.md, experiments/day3/SUMMARY.md, experiments/tables/*.csv/.md,
      experiments/day3/*.csv, experiments/data-card.md, experiments/concept-bank.md,
      notes/synthesis.md, notes/state.md).
  5. [[TODO / [CITE placeholder listing.

Usage: python3 scripts/qa_draft_check.py [draft/paper.md]
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return Path(p).read_text(encoding="utf-8", errors="replace")


def main():
    draft_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "draft/paper.md"
    if not draft_path.exists():
        sys.exit(f"Draft not found: {draft_path}")
    text = read(draft_path)
    print(f"Draft: {draft_path} ({len(text.splitlines())} lines, {len(text.split())} words)\n")

    # ---- 1. citations -----------------------------------------------------
    bib = read(ROOT / "refs.bib")
    bibkeys = set(re.findall(r"^@\w+\{([^,]+),", bib, flags=re.M))
    used = set()
    for m in re.finditer(r"\\cite[a-z]*\{([^}]+)\}", text):
        used |= {k.strip() for k in m.group(1).split(",")}
    for m in re.finditer(r"\[@([A-Za-z0-9_\-:]+)\]", text):
        used.add(m.group(1))
    # multi-key brackets, e.g. [@a; @b]
    for m in re.finditer(r"\[((?:@[A-Za-z0-9_\-:]+\s*;\s*)+@[A-Za-z0-9_\-:]+)\]", text):
        for k in m.group(1).split(";"):
            used.add(k.strip().lstrip("@"))
    # bare [key] patterns matching known bibkeys or key-looking tokens
    for m in re.finditer(r"\[([A-Za-z][A-Za-z0-9_\-]+(?:,\s*[A-Za-z][A-Za-z0-9_\-]+)*)\]", text):
        for k in m.group(1).split(","):
            k = k.strip()
            if k in bibkeys or re.fullmatch(r"[a-z]+20[0-9]{2}[a-z0-9]+", k):
                used.add(k)
    unknown = sorted(k for k in used if k not in bibkeys and k.lower() not in {"todo"})
    print(f"1. citation keys used: {len(used)}; not in refs.bib: {unknown if unknown else 'none'}")

    # ---- 2. bare leakage --------------------------------------------------
    bare = []
    for i, line in enumerate(text.splitlines(), 1):
        for m in re.finditer(r"leakage", line, flags=re.I):
            left = line[max(0, m.start() - 22):m.start()]
            if not re.search(r"(concept|bottleneck|data)\s+$", left, flags=re.I) and \
               not re.search(r"(concept|bottleneck|data)\s+$", left, flags=re.I):
                # allow 'leakage' inside hyphenated compounds like concept-leakage
                if not re.search(r"(concept|bottleneck|data)[\s\-]$", left, flags=re.I):
                    bare.append((i, line.strip()[:160]))
    print(f"2. bare 'leakage' occurrences: {len(bare)}")
    for i, l in bare[:40]:
        print(f"   L{i}: {l}")

    # ---- 3. uM ------------------------------------------------------------
    um = [(i, l.strip()[:160]) for i, l in enumerate(text.splitlines(), 1)
          if re.search(r"(µ|μ|u)M\b|micromolar", l)]
    print(f"\n3. uM/micromolar mentions: {len(um)} (manual check: only CPJUMP1 contrast allowed)")
    for i, l in um[:20]:
        print(f"   L{i}: {l}")

    # ---- 4. numeric traceability -----------------------------------------
    sources = [
        "experiments/RESULTS.md", "experiments/day3/SUMMARY.md", "experiments/data-card.md",
        "experiments/concept-bank.md", "experiments/protocol.md", "notes/synthesis.md",
        "notes/state.md", "notes/writer_handoff.md",
    ]
    srcs = [ROOT / s for s in sources if (ROOT / s).exists()]
    srcs += sorted((ROOT / "experiments/tables").glob("*.csv"))
    srcs += sorted((ROOT / "experiments/tables").glob("*.md"))
    srcs += sorted((ROOT / "experiments/day3").glob("*.csv"))
    srcs += sorted((ROOT / "experiments/metrics/primary").glob("*.csv"))
    srcs += sorted((ROOT / "experiments/metrics/heldout_moa").glob("*.csv"))
    corpus = "\n".join(read(p) for p in srcs)

    # normalize: strip markdown noise; candidate numbers of >=3 sig chars with a decimal point
    numpat = re.compile(r"(?<![\w.])-?\d+\.\d+")
    nums = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        # skip code blocks that are latex or bib-like
        for m in numpat.finditer(line):
            tok = m.group(0)
            nums.setdefault(tok, []).append(lineno)
    unmatched = []
    for tok, lines in nums.items():
        cand = tok.lstrip("-")
        variants = {cand, tok, cand.rstrip("0").rstrip("."), f"{float(cand):.4f}", f"{float(cand):.3f}",
                    f"{float(cand):.2f}", f"{float(cand):.1f}", f"{float(cand):.0f}"}
        if not any(v in corpus for v in variants if v):
            unmatched.append((tok, lines[:3]))
    print(f"\n4. decimal tokens: {len(nums)}; not found verbatim in verified sources: {len(unmatched)}")
    for tok, lines in sorted(unmatched)[:80]:
        print(f"   {tok} (L{','.join(map(str, lines))})")

    # ---- 5. placeholders --------------------------------------------------
    todos = [(i, l.strip()[:180]) for i, l in enumerate(text.splitlines(), 1) if "TODO" in l]
    cites = [(i, l.strip()[:180]) for i, l in enumerate(text.splitlines(), 1) if re.search(r"\[CITE", l)]
    print(f"\n5. [[TODO]] placeholders: {len(todos)}; [CITE: ] placeholders: {len(cites)}")
    for i, l in todos[:40]:
        print(f"   TODO L{i}: {l}")
    for i, l in cites[:40]:
        print(f"   CITE L{i}: {l}")

    # ---- 6. figure references --------------------------------------------
    figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    print(f"\n6. figure/image references: {len(figs)}")
    for f in figs:
        p = (draft_path.parent / f).resolve()
        print(f"   {'OK ' if p.exists() else 'MISSING'} {f}")


if __name__ == "__main__":
    main()
