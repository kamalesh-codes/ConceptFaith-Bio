#!/usr/bin/env python3
"""Export the protocol v2.0–v2.2 tables (Tables 12–21) of draft/paper.md to standalone files.

The v1.0 tables live in experiments/tables/table1..table7 (frozen). The method and replication
arms added Tables 12–21, which until now existed only inline in draft/paper.md and
experiments/RESULTS.md §11. This script writes NEW files (no frozen file is touched):

    experiments/tables/method_table12_m1_lambda.md / .csv
    ...
    experiments/tables/method_table21_row10_jump_secondary.md / .csv

The export is verbatim from draft/paper.md (whose decimal tokens are checked against verified
sources by scripts/qa_draft_check.py); each file carries a provenance header and the caption.
A caption may carry two pipe-table blocks (Table 20); the CSV keeps them in order, separated by
a blank line.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "draft" / "paper.md"
OUTDIR = ROOT / "experiments" / "tables"

SLUGS = {
    12: "m1_lambda",
    13: "s1_head_gap",
    14: "ablation_lambda_s2",
    15: "ablation_accuracy",
    16: "ablation_h3_links",
    17: "d1_bootstrap",
    18: "row8_heldout_moa",
    19: "row9_loco",
    20: "row10_jump_primary",
    21: "row10_jump_secondary",
}


def pipe_rows(block: list[str]) -> list[list[str]]:
    rows = []
    for ln in block:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        rows.append(cells)
    return rows


def main() -> int:
    lines = DRAFT.read_text(encoding="utf-8").splitlines()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    written = []
    for i, ln in enumerate(lines):
        m = re.match(r"\*\*Table (\d+)\. (.*)\*\*\s*$", ln)
        if not m:
            continue
        num = int(m.group(1))
        if num not in SLUGS:
            continue
        j = i + 1
        blocks: list[list[str]] = []
        cur: list[str] = []
        note = ""
        while j < len(lines):
            s = lines[j]
            if s.startswith("|"):
                cur.append(s)
            elif not s.strip():
                if cur:
                    blocks.append(cur)
                    cur = []
            elif s.startswith("*") and not s.startswith("**"):
                note = s
                j += 1
                break
            else:
                break
            j += 1
        if cur:
            blocks.append(cur)
        base = f"method_table{num}_{SLUGS[num]}"
        md = [
            f"# Table {num}. {m.group(2)}",
            "",
            f"> Exported verbatim from `draft/paper.md` by `scripts/export_method_tables.py` "
            f"(2026-12-26). Source numbers: `experiments/RESULTS.md` §11; machine-readable "
            f"outputs under `experiments/metrics/pgcbm/` and `experiments/metrics/jump_moa/`.",
            "",
        ]
        for bi, b in enumerate(blocks):
            if bi:
                md.append("")
            md.extend(b)
        if note:
            md.extend(["", note])
        md.append("")
        (OUTDIR / f"{base}.md").write_text("\n".join(md), encoding="utf-8")

        csv_lines = []
        for bi, b in enumerate(blocks):
            if bi:
                csv_lines.append("")
            for r in pipe_rows(b):
                csv_lines.append(",".join('"' + c.replace('"', '""') + '"' for c in r))
        (OUTDIR / f"{base}.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
        written.append(base)
    print(f"wrote {len(written)} table pairs:")
    for b in written:
        print("  ", b)
    if len(written) != len(SLUGS):
        print(f"WARNING: expected {len(SLUGS)} tables, wrote {len(written)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
