#!/usr/bin/env python3
"""
Find and fetch the preprint of every corpus article whose peer-review reports
are published (results/human_review_availability.csv). The earliest preprint
version is the closest available proxy for the manuscript the human
reviewers saw.

Discovery, in order:
  1. the publisher XML's own preprint link (eLife, PLOS), from papers/_source_xml/;
  2. Crossref relations: has-preprint on the article, or a preprint asserting
     is-preprint-of it (Research Square "In Review", bioRxiv, ...);
  3. a Crossref title search over posted content, then an arXiv title search,
     accepted only for a near-identical title with the same first-author surname.

Version 1 is fetched and written in the corpus text format
(TITLE / ABSTRACT / BODY / floats) to papers/_preprints/<stem>.txt:
  - bioRxiv / medRxiv: the version's JATS XML, through the same extractor as the corpus;
  - Research Square: the structured sections and figure legends of the article page;
  - arXiv: pdftotext of the v1 PDF (no structured source).
Raw sources are cached in papers/_preprints/_raw/ (Research Square author emails dropped).
Writes results/human_baseline_preprints.csv.

Usage:
    python3 fetch_preprints.py
"""

import csv
import difflib
import html
import json
import re
import subprocess
import sys
import time
import unicodedata
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET

import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from common.fetch_ccby_topup import extract_text_epmc  # noqa: E402

AVAIL_CSV = ROOT / "results" / "human_review_availability.csv"
XML_DIR = ROOT / "papers" / "_source_xml"
OUT_DIR = ROOT / "papers" / "_preprints"
RAW_DIR = OUT_DIR / "_raw"
OUT_CSV = ROOT / "results" / "human_baseline_preprints.csv"

XLINK = "{http://www.w3.org/1999/xlink}href"
PREPRINT_DOI = re.compile(r"10\.(?:1101|64898|21203|2139|48550|20944|31219|31234|31235|22541|26434)/[^\s\"'<>]+", re.I)
SERVER_RANK = {"Research Square": 0, "bioRxiv": 1, "medRxiv": 1, "arXiv": 2}

session = requests.Session()
session.headers.update({"User-Agent": "llm-peer-review-study/1.0"})


def get(url, **kw):
    for attempt in range(3):
        try:
            r = session.get(url, timeout=60, **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(3 * (attempt + 1))
                continue
            return r
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    return None


def norm(t):
    t = unicodedata.normalize("NFKD", html.unescape(re.sub(r"<[^>]+>", " ", t or ""))).lower()
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t).split())


def server_of(doi):
    d = doi.lower()
    if d.startswith("10.21203/"):
        return "Research Square"
    if d.startswith(("10.1101/", "10.64898/")):
        return "bioRxiv/medRxiv"
    if d.startswith("10.48550/") or d.startswith("arxiv:"):
        return "arXiv"
    if d.startswith("10.2139/"):
        return "SSRN"
    return "other"


def base_of(doi):
    """Strip a version suffix so v1/v2 of one preprint count once."""
    d = doi.lower().rstrip(".")
    d = re.sub(r"/v\d+$", "", d)            # Research Square .../v2
    d = re.sub(r"(\d)v\d+$", r"\1", d)      # bioRxiv 2024.01.01.123456v2, arXiv 2101.00001v3
    return d


# ---------------------------------------------------------------- publisher XML
def article_meta(doi):
    root = ET.fromstring((XML_DIR / (doi.replace("/", "_") + ".xml")).read_text(encoding="utf-8"))
    article = root if root.tag == "article" else root.find(".//article")
    meta = article.find("front/article-meta")
    title = "".join(meta.find("title-group/article-title").itertext())
    surname = meta.findtext(".//contrib[@contrib-type='author']/name/surname") or ""
    received = meta.find("history/date[@date-type='received']")
    rec = ""
    if received is not None:
        y, m, d = (received.findtext(k) for k in ("year", "month", "day"))
        rec = f"{y}-{int(m or 1):02d}-{int(d or 1):02d}" if y else ""
    links = []
    for el in list(meta.iter("related-article")) + list(meta.iter("pub-history")):
        if el.tag == "related-article" and el.get("related-article-type") != "preprint":
            continue
        for node in el.iter():
            for val in (node.get(XLINK) or "", "".join(node.itertext())):
                links += PREPRINT_DOI.findall(val)
    return {"title": title, "surname": surname, "received": rec, "xml_links": links}


# ---------------------------------------------------------------- Crossref / arXiv
def crossref_links(doi):
    out = []
    r = get(f"https://api.crossref.org/works/{doi}")
    if r is not None and r.ok:
        out += [x["id"] for x in r.json()["message"].get("relation", {}).get("has-preprint", [])]
    variants = {doi, re.sub(r"^10\.7554/elife", "10.7554/eLife", doi)}
    for v in variants:
        r = get("https://api.crossref.org/works", params={"filter": f"relation.object:{v}", "rows": 20})
        if r is not None and r.ok:
            out += [i["DOI"] for i in r.json()["message"]["items"]
                    if i.get("type") == "posted-content" and "is-preprint-of" in i.get("relation", {})]
    return out


def title_matches(cand_title, cand_surnames, meta):
    ratio = difflib.SequenceMatcher(None, norm(cand_title), norm(meta["title"])).ratio()
    return ratio >= 0.9 and norm(meta["surname"]) in {norm(s) for s in cand_surnames}


def crossref_title_search(meta):
    r = get("https://api.crossref.org/works", params={
        "query.bibliographic": meta["title"], "filter": "type:posted-content", "rows": 5,
        "select": "DOI,title,author"})
    if r is None or not r.ok:
        return []
    return [i["DOI"] for i in r.json()["message"]["items"]
            if title_matches((i.get("title") or [""])[0], [a.get("family", "") for a in i.get("author", [])][:1], meta)]


def arxiv_title_search(meta):
    words = " AND ".join(f"ti:{w}" for w in norm(meta["title"]).split()[:12] if len(w) > 3)
    r = get("http://export.arxiv.org/api/query", params={"search_query": words, "max_results": 5})
    time.sleep(3)
    if r is None or not r.ok:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    hits = []
    for e in ET.fromstring(r.text).findall("a:entry", ns):
        t = e.findtext("a:title", "", ns)
        first = (e.find("a:author/a:name", ns).text or "").split()[-1:] if e.find("a:author/a:name", ns) is not None else []
        if title_matches(t, first, meta):
            hits.append("arxiv:" + e.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1])
    return hits


# ---------------------------------------------------------------- fetchers (v1)
def html_to_text(s):
    s = re.sub(r"</(p|li|h\d|tr|div)>|<br\s*/?>", "\n", s or "", flags=re.I)
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    return "\n".join(" ".join(line.split()) for line in s.splitlines() if line.strip())


def pdf_text(url, dest):
    r = get(url)
    if r is None or not r.ok or not r.content.startswith(b"%PDF"):
        return None
    dest.write_bytes(r.content)
    return subprocess.run(["pdftotext", str(dest), "-"], capture_output=True, text=True).stdout


def fetch_biorxiv(pdoi, stem):
    pdoi = base_of(pdoi)
    for server in ("biorxiv", "medrxiv"):
        r = get(f"https://api.biorxiv.org/details/{server}/{pdoi}")
        coll = r.json().get("collection", []) if r is not None and r.ok else []
        if coll:
            break
    else:
        return None
    versions = sorted(coll, key=lambda v: int(v["version"]))
    v1 = versions[0]
    common = {"server": "bioRxiv" if server == "biorxiv" else "medRxiv", "preprint_doi": f"{pdoi}v1",
              "versions": len(versions), "v1_date": v1["date"], "license": v1["license"]}
    x = get(v1["jatsxml"])
    if x is None or not x.ok or "<article" not in x.text[:2000]:
        body = pdf_text(f"https://www.{server}.org/content/{pdoi}v1.full.pdf", RAW_DIR / f"{stem}.{server}.pdf")
        if not body:
            return {**common, "fetch_status": "neither JATS nor PDF available for v1"}
        return {**common, "text": f"TITLE: {v1['title']}\n\nABSTRACT:\n{v1.get('abstract', '')}\n\nBODY:\n{body}",
                "source_format": "pdf_text"}
    (RAW_DIR / f"{stem}.xml").write_text(x.text, encoding="utf-8")
    text, _ = extract_text_epmc(x.text)
    return {**common, "text": text, "source_format": "jats"}


def fetch_research_square(pdoi, stem):
    rs_id = re.search(r"rs-\d+", pdoi.lower()).group(0)
    r = get(f"https://www.researchsquare.com/article/{rs_id}/v1")
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', r.text, re.S) if r is not None and r.ok else None
    if not m:
        return {"fetch_status": f"page not readable (HTTP {getattr(r, 'status_code', 'error')})"}
    d = json.loads(m.group(1))["props"]["pageProps"]["initialData"]
    keep = {k: d.get(k) for k in ("identity", "doi", "manuscriptTitle", "manuscriptAbstract", "fulltext", "license",
                                  "createdAt", "postedDate", "versionCreatedAt", "nonDraftVersions", "vorDoi",
                                  "articleType")}
    keep["files"] = [{"title": f.get("title"), "legend": f.get("legend")} for f in d.get("files", [])]
    (RAW_DIR / f"{stem}.researchsquare.json").write_text(json.dumps(keep, indent=1), encoding="utf-8")

    skip = re.compile(r"^(references|declarations|supplementary|additional declarations)", re.I)
    sections = [f"{s.get('header') or ''}\n{html_to_text(s.get('content'))}" for s in d.get("fulltext", [])
                if not skip.match((s.get("header") or "").strip())]
    meta = {"server": "Research Square", "preprint_doi": f"10.21203/rs.3.{rs_id}/v1",
            "versions": len(d.get("nonDraftVersions") or []), "v1_date": (d.get("versionCreatedAt") or "")[:10],
            "license": (d.get("license") or {}).get("name", ""), "vor_doi": d.get("vorDoi", "")}
    if not any(len(s.split()) > 50 for s in sections):  # author-supplied PDF: no structured sections
        url = next((f.get("url") for f in d.get("files", []) if f.get("role") == "manuscript-pdf"), None)
        body = pdf_text(url, RAW_DIR / f"{stem}.researchsquare.pdf") if url else None
        if not body:
            return {**meta, "fetch_status": "PDF-only preprint, PDF not available"}
        return {**meta, "text": f"TITLE: {html_to_text(d.get('manuscriptTitle'))}\n\nABSTRACT:\n"
                f"{html_to_text(d.get('manuscriptAbstract'))}\n\nBODY:\n{body}", "source_format": "pdf_text"}
    legends = [f"{f.get('title')}: {html_to_text(f.get('legend'))}" for f in d.get("files", []) if f.get("legend")]
    parts = [f"TITLE: {html_to_text(d.get('manuscriptTitle'))}\n",
             f"ABSTRACT:\n{html_to_text(d.get('manuscriptAbstract'))}\n",
             "BODY:\n" + "\n\n".join(sections)]
    if legends:
        parts.append("\n\nTABLES AND FIGURES NOT SHOWN IN MAIN TEXT ABOVE:\n" + "\n".join(legends))
    return {**meta, "text": "\n".join(parts), "source_format": "researchsquare_html"}


def fetch_arxiv(pdoi, stem):
    aid = re.sub(r"v\d+$", "", pdoi.split(":", 1)[-1].replace("10.48550/arXiv.", "").replace("10.48550/arxiv.", ""))
    r = get("http://export.arxiv.org/api/query", params={"id_list": aid})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    e = ET.fromstring(r.text).find("a:entry", ns)
    title, abstract = e.findtext("a:title", "", ns), e.findtext("a:summary", "", ns)
    pdf = get(f"https://arxiv.org/pdf/{aid}v1")
    time.sleep(3)
    if pdf is None or not pdf.ok:
        return {"server": "arXiv", "fetch_status": "v1 PDF not available"}
    p = RAW_DIR / f"{stem}.arxiv.pdf"
    p.write_bytes(pdf.content)
    body = subprocess.run(["pdftotext", str(p), "-"], capture_output=True, text=True).stdout
    return {"server": "arXiv", "preprint_doi": f"10.48550/arXiv.{aid}v1", "versions": "",
            "v1_date": e.findtext("a:published", "", ns)[:10], "license": "",
            "text": f"TITLE: {' '.join(title.split())}\n\nABSTRACT:\n{' '.join(abstract.split())}\n\nBODY:\n{body}",
            "source_format": "pdf_text"}


FETCHERS = {"Research Square": fetch_research_square, "bioRxiv/medRxiv": fetch_biorxiv, "arXiv": fetch_arxiv}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows_in = [r for r in csv.DictReader(AVAIL_CSV.open(encoding="utf-8"))
               if r["status"] in ("review_file", "embedded_reports")]
    if len(sys.argv) > 1:  # optional DOIs to restrict a test run; the CSV is then not written
        rows_in = [r for r in rows_in if r["doi"] in sys.argv[1:]]
    rows = []
    for i, r in enumerate(rows_in, 1):
        doi, stem = r["doi"], r["doi"].replace("/", "_")
        meta = article_meta(doi)
        found = {}
        for via, links in (("publisher_xml", meta["xml_links"]), ("crossref_relation", crossref_links(doi))):
            for link in links:
                found.setdefault(base_of(link), (link, via))
        if not found:
            for link in crossref_title_search(meta):
                found.setdefault(base_of(link), (link, "crossref_title_match"))
        if not found:
            for link in arxiv_title_search(meta):
                found.setdefault(base_of(link), (link, "arxiv_title_match"))

        out = {"doi": doi, "journal": r["journal"], "journal_received": meta["received"],
               "all_preprints": "; ".join(sorted(found)), "found_via": "", "server": "", "preprint_doi": "",
               "versions": "", "v1_date": "", "days_v1_minus_received": "", "license": "",
               "source_format": "", "words": "", "fetch_status": "no preprint found"}
        candidates = sorted(found.values(), key=lambda lv: SERVER_RANK.get(server_of(lv[0]).split("/")[0], 9))
        for link, via in candidates:
            fetcher = FETCHERS.get(server_of(link))
            if fetcher is None:
                out.update(found_via=via, server=server_of(link), preprint_doi=link,
                           fetch_status=f"found on {server_of(link)}, not fetched")
                continue
            res = fetcher(link, stem) or {"fetch_status": "not found on server"}
            out.update(found_via=via, preprint_doi=res.get("preprint_doi", link),
                       **{k: res.get(k, "") for k in ("versions", "v1_date", "license", "source_format")})
            out["server"] = res.get("server") or server_of(link)
            if res.get("text"):
                (OUT_DIR / f"{stem}.txt").write_text(res["text"], encoding="utf-8")
                out["words"] = len(res["text"].split())
                out["fetch_status"] = "ok"
                if res.get("vor_doi") and res["vor_doi"].lower() != doi.lower():
                    out["fetch_status"] = f"ok (Research Square links to {res['vor_doi']})"
                break
            out["fetch_status"] = res.get("fetch_status", "fetch failed")
        if out["v1_date"] and meta["received"]:
            out["days_v1_minus_received"] = (date.fromisoformat(out["v1_date"][:10]) - date.fromisoformat(meta["received"])).days
        rows.append(out)
        print(f"[{i}/{len(rows_in)}] {doi} ({r['journal']}): {out['server'] or '-'} {out['preprint_doi']} "
              f"{out['fetch_status']} {out['words']}", file=sys.stderr)
        time.sleep(0.5)

    if len(sys.argv) > 1:
        print(json.dumps(rows, indent=1), file=sys.stderr)
        return
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {OUT_CSV}", file=sys.stderr)


if __name__ == "__main__":
    main()
