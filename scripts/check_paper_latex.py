#!/usr/bin/env python3
"""Validate the compiled LaTeX manuscript against the Markdown source.

Checks (all deterministic, no network, no writes):

1. build artefacts exist (``draft/latex_build/paper.pdf``, ``.log``, ``.bbl``);
2. the LaTeX log has no errors, no undefined citations/references and no
   overfull boxes beyond ``--max-overfull``;
3. the bibliography has exactly the keys cited in ``draft/paper.md`` (and
   ``draft/paper.bib``), all of them cited (no orphan entries);
4. ``\\includegraphics`` count equals the image count in ``draft/paper.md``;
5. table/figure numbering: every ``Table N.`` (1..21) and ``Figure N.`` /
   ``Figure S1.`` label that occurs in the Markdown occurs in the PDF text;
6. decimal-token multiset of the Markdown body (everything before
   ``## References``, headings excluded) is a sub-multiset of the PDF text
   (hyphenated line breaks are re-joined before tokenising).

Usage:  python scripts/check_paper_latex.py [--max-overfull 0] [--quiet]
Exit code 0 iff every check passes.
"""

from __future__ import annotations

import argparse
import collections
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "draft"
BUILD = DRAFT / "latex_build"


def pdf_text(pdf: Path) -> str:
    exe = shutil.which("pdftotext")
    if exe is None:
        raise SystemExit("pdftotext not found")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "paper.txt"
        subprocess.run([exe, str(pdf), str(out)], check=True)
        return out.read_text(errors="replace")


def normalise(text: str) -> str:
    for ch in ("\u2013", "\u2212", "\u2014"):
        text = text.replace(ch, "-")
    text = text.replace("\u00ad", "")
    return re.sub(r"-\s*\n\s*", "-", text)


def md_body(md: str) -> str:
    body = md.split("## References")[0]
    return "\n".join(l for l in body.splitlines() if not l.startswith("#"))


def md_cited_keys(md: str) -> set[str]:
    body = md_body(md)
    return set(re.findall(r"@([A-Za-z0-9_]+)", body))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-overfull", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    fail: list[str] = []

    def check(ok: bool, label: str, detail: str = "") -> None:
        if not args.quiet:
            print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
        if not ok:
            fail.append(label)

    pdf, log, bbl = BUILD / "paper.pdf", BUILD / "paper.log", BUILD / "paper.bbl"
    for p in (pdf, log, bbl):
        check(p.exists(), f"build artefact {p.relative_to(ROOT)}")
    if fail:
        print("\n".join(fail))
        return 1

    md = (DRAFT / "paper.md").read_text()
    tex = (DRAFT / "paper.tex").read_text()
    logtxt = log.read_text(errors="replace")
    bbltxt = bbl.read_text(errors="replace")
    text = normalise(pdf_text(pdf))

    # 2. log
    errors = [l for l in logtxt.splitlines() if l.startswith("! ")]
    check(not errors, "no LaTeX errors", f"{len(errors)}")
    undef = [
        l
        for l in logtxt.splitlines()
        if re.search(r"(Citation|Reference) .* undefined", l)
    ]
    check(not undef, "no undefined citations/references", f"{len(undef)}")
    n_over = logtxt.count("Overfull")
    check(n_over <= args.max_overfull, f"overfull boxes <= {args.max_overfull}", str(n_over))

    # 3. bibliography
    md_keys = md_cited_keys(md)
    bib_keys = set(re.findall(r"^@\w+\{([^,]+),", (DRAFT / "paper.bib").read_text(), re.M))
    bbl_keys = set(re.findall(r"\\entry\{([^}]+)\}", bbltxt))
    check(md_keys == bib_keys, "Markdown keys == paper.bib keys", f"{len(md_keys)} vs {len(bib_keys)}")
    check(bbl_keys == md_keys, "bbl entries == Markdown keys", f"{len(bbl_keys)} vs {len(md_keys)}")
    tex_keys: set[str] = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        tex_keys |= {k.strip() for k in m.group(1).split(",")}
    check(tex_keys == md_keys, "tex \\cite keys == Markdown keys", f"{len(tex_keys)}")

    # 4. images
    n_inc = tex.count("\\includegraphics")
    md_imgs = len(re.findall(r"!\[", md))
    check(n_inc == md_imgs, "includegraphics count == Markdown images", f"{n_inc} vs {md_imgs}")
    missing_gfx = [g for g in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
                   if not any((DRAFT / d / (g + ".png")).exists() or (DRAFT / d / g).exists()
                              for d in ("../experiments/figures", "../experiments/day3", ".."))]
    check(not missing_gfx, "all graphic files resolve", ", ".join(missing_gfx))

    # 5. numbering
    md_tables = sorted({int(m) for m in re.findall(r"Table (\d+)\.", md_body(md))})
    md_figs = sorted({int(m) for m in re.findall(r"Figure (\d+)\.", md_body(md))})
    miss_tab = [n for n in md_tables if not re.search(rf"Table {n}\.", text)]
    miss_fig = [n for n in md_figs if not re.search(rf"Figure {n}\.", text)]
    check(not miss_tab, "all Markdown 'Table N.' labels present in PDF", str(miss_tab))
    check(not miss_fig, "all Markdown 'Figure N.' labels present in PDF", str(miss_fig))
    if "Figure S1." in md_body(md):
        check("Figure S1." in text, "Figure S1. present in PDF")

    # 6. decimals
    t_md = collections.Counter(re.findall(r"\d+\.\d+", md_body(md)))
    t_pdf = collections.Counter(re.findall(r"\d+\.\d+", text))
    missing = t_md - t_pdf
    check(not missing, "decimal-token multiset: Markdown body ⊆ PDF",
          f"{sum(t_md.values())} md tokens, {sum(missing.values())} missing "
          + (str(sorted(missing.items(), key=lambda kv: -kv[1])[:10]) if missing else ""))

    if fail:
        print("\nFAILED: " + "; ".join(fail))
        return 1
    if not args.quiet:
        print("\nall checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
