"""Check that the result numbers in the README and RESULTS_SUMMARY come from
results/summary.json, and that the documents follow the content rules.

Result numbers are written inside marked regions:

    <!-- results -->  ...  <!-- /results -->

Every number in such a region must equal some value in summary.json (or 100
times it, for percentages) when that value is rounded to the number of decimals
shown. Integers 0 to 10 are exempt (counts such as "3 of 4" are checked through
the summary values anyway when written with a larger count). Outside the
regions, numbers are not checked (parameter ranges, references, units).

Usage: uv run python scripts/check_docs.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "docs" / "RESULTS_SUMMARY.md"]
ALL_TEXT = [
    *DOCS,
    ROOT / "docs" / "METHODS.md",
    ROOT / "docs" / "WALKTHROUGH.md",
    ROOT / "docs" / "DECISIONS.md",
]
FORBIDDEN = [r"\bPhD\b", r"\bproposal\b", r"\bClaude\b", r"Co-Authored", chr(0x2014)]  # em dash
REGION = re.compile(r"<!-- results -->(.*?)<!-- /results -->", re.S)
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?(?![\w.])")


def flatten(obj: object) -> list[float]:
    out: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            out += flatten(v)
    elif isinstance(obj, list):
        for v in obj:
            out += flatten(v)
    elif isinstance(obj, bool):
        pass
    elif isinstance(obj, int | float):
        out.append(float(obj))
    return out


def decimals(tok: str) -> int:
    if "e" in tok.lower():
        return -1
    return len(tok.split(".")[1]) if "." in tok else 0


def matches(tok: str, values: list[float]) -> bool:
    x = float(tok)
    d = decimals(tok)
    for v in values:
        for cand in (v, 100 * v, abs(v), 100 * abs(v)):
            if d < 0:
                if abs(cand - x) <= 0.005 * abs(x):
                    return True
            elif round(cand, d) == x or abs(round(cand, d) - x) < 0.5 * 10**-d + 1e-12:
                return True
    return False


def main() -> int:
    summary = json.loads((ROOT / "results" / "summary.json").read_text())
    values = flatten(summary)
    errors = []
    for doc in DOCS:
        if not doc.exists():
            errors.append(f"{doc.name}: missing")
            continue
        text = doc.read_text()
        regions = REGION.findall(text)
        if not regions:
            errors.append(f"{doc.name}: no results region")
        for reg in regions:
            for tok in NUMBER.findall(reg):
                x = float(tok)
                if x.is_integer() and 0 <= x <= 10:
                    continue
                if not matches(tok, values):
                    errors.append(f"{doc.name}: {tok} not found in results/summary.json")
        for word in ("2D", "idealized"):
            if word not in text:
                errors.append(f"{doc.name}: the word '{word}' is missing")
    for doc in ALL_TEXT:
        if not doc.exists():
            continue
        text = doc.read_text()
        for pat in FORBIDDEN:
            if re.search(pat, text, re.I if pat.startswith(r"\b") else 0):
                errors.append(f"{doc.name}: forbidden pattern {pat!r}")
    readme = (ROOT / "README.md").read_text()
    line = "<!-- Acknowledgements and tooling note: to be written by the author -->"
    if line not in readme:
        errors.append("README.md: acknowledgements placeholder line missing")
    for e in errors:
        print("FAIL", e)
    print("ok" if not errors else f"{len(errors)} problem(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
