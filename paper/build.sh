#!/bin/sh
# Recompute all tables from ../results and build main.pdf.
set -eu
cd "$(dirname "$0")"
rm -rf generated
python3 numbers.py >/dev/null
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null 2>&1 || { grep -nE -A5 '^!' main.log; exit 1; }
grep -nE 'Overfull|undefined|multiply' main.log || echo "clean"
