#!/usr/bin/env python3
"""
Fills the yellow {{tokens}} of ML_Case_Study_Report_DRAFT.docx with the numbers and figures
produced by mercari_price_prediction.py.

Usage:
    python fill_report.py --template ML_Case_Study_Report_DRAFT.docx --results results \
                          --out ML_Case_Study_Report_FINAL.docx
Needs: pip install python-docx
"""
import argparse
import json
import os
import re

import docx
from docx.shared import Inches

ap = argparse.ArgumentParser()
ap.add_argument("--template", required=True)
ap.add_argument("--results", required=True, help="folder written by mercari_price_prediction.py")
ap.add_argument("--out", required=True)
args = ap.parse_args()

tokens = json.load(open(os.path.join(args.results, "tokens.json")))
fig_dir = os.path.join(args.results, "figures")
doc = docx.Document(args.template)
TOK = re.compile(r"^\{\{([^}]+)\}\}$")
missing = set()


def resolve(key):
    cur = tokens
    for part in key.split("."):
        try:
            cur = cur[int(part)] if isinstance(cur, list) else cur[part]
        except (KeyError, IndexError, ValueError):
            return None
    return cur if isinstance(cur, str) else None


def all_paragraphs(d):
    for p in d.paragraphs:
        yield p
    for t in d.tables:
        for row in t.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    yield p


n_text = n_fig = 0
for p in all_paragraphs(doc):
    for run in list(p.runs):
        m = TOK.match(run.text.strip())
        if not m:
            continue
        key = m.group(1)
        if key.startswith("FIG:"):
            name, width = key[4:].split("|")
            path = os.path.join(fig_dir, name + ".png")
            if not os.path.exists(path):
                missing.add(key)
                continue
            run.text = ""
            run.font.highlight_color = None
            run.add_picture(path, width=Inches(float(width)))
            n_fig += 1
        else:
            val = resolve(key)
            if val is None:
                if re.search(r"\.\d+", key):   # list item that does not exist
                    run.text = "–"
                    run.font.highlight_color = None
                else:
                    missing.add(key)
                continue
            run.text = val
            run.font.highlight_color = None
            n_text += 1

doc.save(args.out)
print(f"Filled {n_text} values and {n_fig} figures -> {args.out}")
if missing:
    print("Tokens that could not be filled:", sorted(missing))
