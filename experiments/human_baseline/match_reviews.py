#!/usr/bin/env python3
"""
Pair each article's first-round human review reports with the preprint version
those reviewers most plausibly saw.

Review reports (all 56 articles in results/human_review_availability.csv):
  - Nature journals: the Peer Review File PDF; first round = the "Version 0:" block,
    split on its "Referee #N" / "Reviewer #N" headings;
  - eLife: the public reviews (referee-report sub-articles) of the reviewed preprint,
    cut before any "Comments on revisions";
  - PLOS: the first decision letter that carries reviewer comments, split on "Reviewer #N:".

Preprint version (articles with a preprint in results/human_baseline_preprints.csv):
  - Research Square "In Review": v1, posted from the submitted manuscript;
  - bioRxiv / medRxiv: for eLife, the version eLife records as the preprint it reviewed;
    otherwise the latest version posted no later than GRACE_DAYS after the journal's
    received date, or v1 if every version is later;
  - arXiv: v1.

Writes papers/_human_baseline/<stem>/{round1_reviews.json, preprint.txt} and
results/human_baseline_matched.csv.

Usage:
    python3 match_reviews.py
"""

import csv
import json
import re
import subprocess
import sys
import urllib.parse
from datetime import date, timedelta
from pathlib import Path
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.fetch_ccby_topup import extract_text_epmc  # noqa: E402
from fetch_preprints import get, pdf_text  # noqa: E402

AVAIL_CSV = ROOT / "results" / "human_review_availability.csv"
PREPRINT_CSV = ROOT / "results" / "human_baseline_preprints.csv"
XML_DIR = ROOT / "papers" / "_source_xml"
PREPRINT_DIR = ROOT / "papers" / "_preprints"
RAW_DIR = ROOT / "papers" / "_human_reviews" / "_raw"
OUT_DIR = ROOT / "papers" / "_human_baseline"
OUT_CSV = ROOT / "results" / "human_baseline_matched.csv"
GRACE_DAYS = 14  # authors often post the preprint shortly after submitting
XLINK = "{http://www.w3.org/1999/xlink}href"


def words(text):
    return len(text.split())


def parse_date(s):
    s = (s or "").strip()[:10]
    if not s:
        return None
    y, m, d = (s.split("-") + ["1", "1"])[:3]
    return date(int(y), int(m), int(d))


# ---------------------------------------------------------------- review reports
# Nature PDFs: heading alone on its line ("Referee #1", "Reviewer #2 (Remarks to the Author):"), so the
# editor's expertise list ("Referee #1: gut immunity") and summaries ("Reviewer #1 thinks ...") stay text.
HEADING_OWN_LINE = re.compile(r"(?m)^[ \t]*(?:Referee|Reviewer)\s*#\s*(\d+)[ \t]*(\([^)\n]*\))?[ \t]*:?[ \t]*$")
# PLOS letters: "Reviewer #1: text", "Referee 2:", "Rev. 1:" at the start of a paragraph.
HEADING_INLINE = re.compile(r"(?m)^[ \t]*(?:Reviewer|Referee|Rev\.?)\s*#?\s*(\d+)[ \t]*(\([^)\n]*\))?[ \t]*(?::|$)")


def split_reviewers(text, heading):
    """Split on reviewer headings and merge sections by reviewer number. Returns (preamble, reports)."""
    marks = list(heading.finditer(text))
    if not marks:
        return text.strip(), []
    merged = {}
    for m, nxt in zip(marks, marks[1:] + [None]):
        body = text[m.end(): nxt.start() if nxt else len(text)].strip()
        sub = (m.group(2) or "").strip()
        if sub and "remarks to the author" not in sub.lower():
            body = f"{sub}\n{body}"
        merged.setdefault(int(m.group(1)), []).append(body)
    reports = [{"reviewer": f"Reviewer {n}", "text": "\n\n".join(b for b in bodies if b)}
               for n, bodies in sorted(merged.items())]
    # an empty line of the editor's expertise list ("Referee #3:") yields a stub, not a report
    return text[: marks[0].start()].strip(), [r for r in reports if words(r["text"]) >= 15]


def springer_reports(doi, href):
    pdf = RAW_DIR / (doi.replace("/", "_") + ".pdf")
    if not pdf.exists():
        url = f"https://static-content.springer.com/esm/{urllib.parse.quote(f'art:{doi}', safe='')}/{href}"
        r = get(url)
        if r is None or not r.ok or not r.content.startswith(b"%PDF"):
            return {"error": f"peer review file not downloadable (HTTP {getattr(r, 'status_code', 'error')})"}
        pdf.parent.mkdir(parents=True, exist_ok=True)
        pdf.write_bytes(r.content)
    text = subprocess.run(["pdftotext", str(pdf), "-"], capture_output=True, text=True).stdout
    text = text.split("Open Access This Peer Review File")[0]
    versions = re.split(r"(?m)^\s*Version \d+:\s*$", text)
    if len(versions) < 2:
        return {"error": "no 'Version 0:' block found"}
    round1 = re.sub(r"(?m)^\s*\(Remarks to the Author\)\s*$", "", versions[1])
    editor, reports = split_reviewers(round1, HEADING_OWN_LINE)
    return {"rounds": len(versions) - 1, "editor": editor, "reports": reports}


def sub_title(sa):
    t = sa.find(".//article-title")
    return " ".join("".join(t.itertext()).split()) if t is not None else ""


def sub_text(sa):
    body = sa.find("body")
    if body is None:
        return ""
    paras = [" ".join("".join(p.itertext()).split()) for p in body.iter("p")]
    return "\n".join(p for p in paras if p) or " ".join("".join(body.itertext()).split())


def elife_reports(root):
    reports = []
    for sa in root.iter("sub-article"):
        if sa.get("article-type") != "referee-report":
            continue
        text = re.split(r"Comments on revisions?:?", sub_text(sa))[0].strip()
        reports.append({"reviewer": sub_title(sa).replace(" (Public review):", "").replace(":", ""), "text": text})
    assessment = next((sub_text(sa) for sa in root.iter("sub-article") if sa.get("article-type") == "editor-report"), "")
    return {"rounds": "", "reports": reports, "editor": assessment}


def plos_reports(root):
    letters = [sa for sa in root.iter("sub-article")
               if sa.get("article-type") in ("editor-report", "aggregated-review-documents")]
    with_reviews = [sa for sa in letters if HEADING_INLINE.search(sub_text(sa))]
    if not with_reviews:
        return {"error": "no decision letter with reviewer comments"}
    editor, reports = split_reviewers(sub_text(with_reviews[0]), HEADING_INLINE)
    return {"rounds": len(with_reviews), "letter": sub_title(with_reviews[0]), "editor": editor, "reports": reports}


# ---------------------------------------------------------------- preprint version
def elife_reviewed_preprint_date(root):
    for e in root.iter("event"):
        desc = " ".join("".join(e.find("event-desc").itertext()).split()) if e.find("event-desc") is not None else ""
        if "published as a preprint" in desc:
            d = e.find("date")
            return date(int(d.findtext("year")), int(d.findtext("month")), int(d.findtext("day")))
    return None


def biorxiv_versions(preprint_doi):
    base = re.sub(r"v\d+$", "", preprint_doi)
    for server in ("biorxiv", "medrxiv"):
        r = get(f"https://api.biorxiv.org/details/{server}/{base}")
        coll = r.json().get("collection", []) if r is not None and r.ok else []
        if coll:
            return server, base, sorted(coll, key=lambda v: int(v["version"]))
    return None, base, []


def pick_biorxiv_version(versions, target, exact=False):
    """exact=True: the version posted on `target` (eLife's record), else the latest posted by then."""
    if exact:
        same = [v for v in versions if parse_date(v["date"]) == target]
        if same:
            return same[-1], "version eLife reviewed"
    posted = [v for v in versions if parse_date(v["date"]) <= target]
    if posted:
        return posted[-1], "latest version posted by then"
    return versions[0], "v1, posted after the reference date"


def fetch_biorxiv_version(server, base, v, dest_pdf):
    x = get(v["jatsxml"])
    if x is not None and x.ok and "<article" in x.text[:2000]:
        return extract_text_epmc(x.text)[0], "jats"
    body = pdf_text(f"https://www.{server}.org/content/{base}v{v['version']}.full.pdf", dest_pdf)
    if body:
        return f"TITLE: {v['title']}\n\nABSTRACT:\n{v.get('abstract', '')}\n\nBODY:\n{body}", "pdf_text"
    return None, ""


def main():
    avail = [r for r in csv.DictReader(AVAIL_CSV.open(encoding="utf-8"))
             if r["status"] in ("review_file", "embedded_reports")]
    preprints = {r["doi"]: r for r in csv.DictReader(PREPRINT_CSV.open(encoding="utf-8"))}
    rows = []
    for i, a in enumerate(avail, 1):
        doi, stem, journal = a["doi"], a["doi"].replace("/", "_"), a["journal"]
        root = ET.fromstring((XML_DIR / f"{stem}.xml").read_text(encoding="utf-8"))
        if a["status"] == "review_file":
            rev = springer_reports(doi, a["href"])
        elif journal == "eLife":
            rev = elife_reports(root)
        else:
            rev = plos_reports(root)

        p = preprints.get(doi, {})
        row = {"doi": doi, "journal": journal, "review_source": a["status"], "review_rounds": rev.get("rounds", ""),
               "round1_reviewers": len(rev.get("reports", [])),
               "round1_words": sum(words(r["text"]) for r in rev.get("reports", [])),
               "review_status": rev.get("error", "ok"),
               "journal_received": p.get("journal_received", ""), "preprint_server": "", "preprint_doi": "",
               "preprint_version": "", "preprint_date": "", "days_preprint_minus_reference": "",
               "version_rule": "", "preprint_words": "", "match": "no preprint"}

        if p.get("fetch_status", "").startswith("ok"):
            server = p["server"]
            row.update(preprint_server=server, preprint_doi=p["preprint_doi"], preprint_version="v1",
                       preprint_date=p["v1_date"], preprint_words=p["words"])
            text = (PREPRINT_DIR / f"{stem}.txt").read_text(encoding="utf-8")
            reference, exact = parse_date(p["journal_received"]), False
            if journal == "eLife":
                reference, exact = elife_reviewed_preprint_date(root), True
            rule = "v1 (In Review: posted from the submitted manuscript)" if server == "Research Square" else "v1"
            if server in ("bioRxiv", "medRxiv") and reference:
                srv, base, versions = biorxiv_versions(p["preprint_doi"])
                if versions:
                    v, rule = pick_biorxiv_version(versions, reference if exact else reference + timedelta(GRACE_DAYS), exact)
                    if v["version"] != "1":
                        new_text, fmt = fetch_biorxiv_version(srv, base, v, RAW_DIR / f"{stem}.preprint_v{v['version']}.pdf")
                        if new_text:
                            text = new_text
                        else:
                            v, rule = versions[0], "v1 (chosen version not retrievable)"
                    row.update(preprint_doi=f"{base}v{v['version']}", preprint_version=f"v{v['version']}",
                               preprint_date=v["date"], preprint_words=words(text))
            elif server in ("bioRxiv", "medRxiv") and journal == "eLife":
                rule = "v1 (eLife record gives no preprint date)"
            row["version_rule"] = rule
            if reference and row["preprint_date"]:
                row["days_preprint_minus_reference"] = (parse_date(row["preprint_date"]) - reference).days
            d = row["days_preprint_minus_reference"]
            if server == "Research Square" or "eLife reviewed" in rule:
                row["match"] = "reviewed version"
            elif d != "" and -365 <= d <= GRACE_DAYS:
                row["match"] = "probable (posted before or at submission)"
            elif d != "":
                row["match"] = f"weak (posted {d} days after submission)"
            else:
                row["match"] = "unverified (no reference date)"

            pair = OUT_DIR / stem
            pair.mkdir(parents=True, exist_ok=True)
            (pair / "preprint.txt").write_text(text, encoding="utf-8")
            (pair / "round1_reviews.json").write_text(json.dumps(
                {"doi": doi, "journal": journal, "preprint_doi": row["preprint_doi"], **rev}, indent=1,
                ensure_ascii=False), encoding="utf-8")
        else:
            (RAW_DIR.parent / f"{stem}.round1.json").write_text(json.dumps(
                {"doi": doi, "journal": journal, **rev}, indent=1, ensure_ascii=False), encoding="utf-8")

        rows.append(row)
        print(f"[{i}/{len(avail)}] {doi} ({journal}): {row['round1_reviewers']} reviewers, "
              f"{row['round1_words']} words | {row['preprint_server'] or '-'} {row['preprint_version']} | {row['match']}",
              file=sys.stderr)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT_CSV}", file=sys.stderr)


if __name__ == "__main__":
    main()
