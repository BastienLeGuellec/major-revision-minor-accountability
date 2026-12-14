#!/usr/bin/env python3
"""
Two facts about each corpus article that the analyses need but that live in the
article files, which are not redistributed: its earliest publication date (from
the source XML in papers/_source_xml/) and whether the text given to the models
still carries a statement of completed peer review. Writes
results/article_metadata.csv, read by figures/brief_stats.py.

Usage:
    python3 article_metadata.py
"""
import csv
import datetime
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_CSV = ROOT / "results" / "article_metadata.csv"
CUE = re.compile(r"Peer review information|thanks .{0,200}for their contribution to the peer review of this work")


def publication_dates():
    pub = {}
    for f in (ROOT / "papers" / "_source_xml").glob("*.xml"):
        x = f.read_text(encoding="utf-8", errors="ignore")
        doi = re.search(r'<article-id pub-id-type="doi">([^<]+)<', x)
        if not doi:
            continue
        dates = []
        for _, body in re.findall(r"<pub-date([^>]*)>(.*?)</pub-date>", x, re.S):
            y, mo, dd = (re.search(rf"<{t}>(\d+)", body) for t in ("year", "month", "day"))
            if y and mo:
                dates.append(datetime.date(int(y.group(1)), int(mo.group(1)), int(dd.group(1)) if dd else 1))
        if dates:
            pub[doi.group(1).strip().lower()] = min(dates)
    return pub


def main():
    corpus = sorted(json.loads((ROOT / "results" / "final_corpus_dois.json").read_text()))
    pub = publication_dates()
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doi", "published", "mentions_peer_review"])
        for doi in corpus:
            text = (ROOT / "papers" / (doi.replace("/", "_") + ".txt")).read_text(encoding="utf-8")
            w.writerow([doi, pub.get(doi.lower(), ""), bool(CUE.search(text))])
    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
