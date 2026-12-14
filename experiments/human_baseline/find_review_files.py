#!/usr/bin/env python3
"""
Which corpus articles have their real peer-review reports published?

For every DOI in results/final_corpus_dois.json, fetch the publisher JATS XML
(Springer Nature OA API or Europe PMC, as in check_licenses.py) and look for:
  - a supplementary file whose caption/label mentions peer review or the
    review process (Nature journals' "Peer Review File", Cell Press's
    "Review Process File", ...);
  - review sub-articles embedded in the XML (eLife public reviews and
    assessments, PLOS "aggregated review documents", decision letters,
    author responses).

The raw XML is cached under papers/_source_xml/ so later extraction does not
depend on re-fetching (live re-fetches can drift).

Usage:
    python3 find_review_files.py            # writes results/human_review_availability.csv
"""

import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from common.check_licenses import fetch_epmc_xml, fetch_springer_xml, is_springer  # noqa: E402

CORPUS = json.loads((ROOT / "results" / "final_corpus_dois.json").read_text())
JOURNAL = json.loads((ROOT / "papers" / "_journal_manifest.json").read_text())
XML_DIR = ROOT / "papers" / "_source_xml"
OUT_CSV = ROOT / "results" / "human_review_availability.csv"

XLINK = "{http://www.w3.org/1999/xlink}href"
REVIEW_SUPP = re.compile(r"peer[ -]?review|review process|reviewer comments|referee report", re.I)
REVIEW_SUB_TYPES = {"referee-report", "editor-report", "decision-letter", "aggregated-review-documents",
                    "author-comment", "reply", "review-report", "evaluation"}


def get_xml(doi):
    cache = XML_DIR / (doi.replace("/", "_") + ".xml")
    if cache.exists():
        return cache.read_text(encoding="utf-8"), "cache"
    if is_springer(doi):
        xml_text, source = fetch_springer_xml(doi), "springer"
    else:
        xml_text, pmcid = fetch_epmc_xml(doi)
        source = f"epmc:{pmcid}"
    if xml_text:
        XML_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(xml_text, encoding="utf-8")
    time.sleep(0.25)
    return xml_text, source


def inspect(xml_text):
    root = ET.fromstring(xml_text)
    article = root if root.tag == "article" else root.find(".//article")
    if article is None:
        return {"error": "no <article> element"}

    supp = []
    for s in article.iter("supplementary-material"):
        text = " ".join("".join(s.itertext()).split())
        label = " ".join((s.findtext("label") or "").split())
        if REVIEW_SUPP.search(text) or REVIEW_SUPP.search(label):
            href = s.get(XLINK) or next((m.get(XLINK) for m in s.iter("media") if m.get(XLINK)), "")
            supp.append({"label": (label or text)[:80], "href": href or ""})

    subs = Counter()
    for sa in article.iter("sub-article"):
        t = sa.get("article-type", "")
        if t in REVIEW_SUB_TYPES:
            subs[t] += 1

    return {"supp": supp, "subs": dict(subs)}


def main():
    rows = []
    for i, doi in enumerate(sorted(CORPUS), 1):
        journal = JOURNAL[doi]
        row = {"doi": doi, "journal": journal}
        try:
            xml_text, source = get_xml(doi)
            row["source"] = source
            found = inspect(xml_text) if xml_text else {"error": "no full-text XML"}
        except Exception as exc:  # noqa: BLE001
            found = {"error": str(exc)}
        if "error" in found:
            row.update(status="error", detail=found["error"])
        elif found["supp"]:
            row.update(status="review_file", detail="; ".join(s["label"] for s in found["supp"]),
                       href=found["supp"][0]["href"])
        elif found["subs"]:
            row.update(status="embedded_reports",
                       detail="; ".join(f"{k} x{v}" for k, v in sorted(found["subs"].items())))
        else:
            row.update(status="none", detail="")
        rows.append(row)
        print(f"[{i}/{len(CORPUS)}] {doi} ({journal}): {row['status']} {row.get('detail', '')}", file=sys.stderr)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["doi", "journal", "source", "status", "detail", "href"])
        w.writeheader()
        w.writerows(rows)

    print(f"\nWrote {OUT_CSV}", file=sys.stderr)
    by_journal = {}
    for r in rows:
        by_journal.setdefault(r["journal"], Counter())[r["status"]] += 1
    for j in sorted(by_journal, key=lambda j: -(by_journal[j]["review_file"] + by_journal[j]["embedded_reports"])):
        print(f"  {j:35} {dict(by_journal[j])}", file=sys.stderr)


if __name__ == "__main__":
    main()
