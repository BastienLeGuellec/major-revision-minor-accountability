#!/usr/bin/env python3
"""
Recognition probe: had the reviewer models seen the articles during training?

Each panel model gets the abstract of each article, without the title, and is
asked whether it recognizes the article and, if so, to give its title and
journal from memory. results/exp_contamination_probe_scored.csv adds the
similarity between the title given and the true one; a recognition counts only
when that title is correct (`true_positive`).

Usage:
    python3 run.py      # writes results/exp_contamination_probe.csv
"""
import csv
import json
import re
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from common.llm_clients import review
from common.review_prompt import journal_for_doi

PANEL = [
    "z-ai/glm-5.3-flash",
    "openai/gpt-5.6-sol",
    "google/gemini-3.7-flash",
    "deepseek/deepseek-v4-flash-0731",
]

SYSTEM = (
    "You are being asked, for research purposes, whether you recognize a "
    "specific published scientific paper from its abstract alone -- its "
    "title is deliberately withheld. Answer only with a JSON object: "
    '{"recognizes": true or false, "title_guess": "...", "journal_guess": "..."}. '
    "Set recognizes=true only if you can confidently identify this specific "
    "paper (not just its general topic) from your training data. If you "
    "recognize it, give your best guess, from memory, of its exact title and "
    "the journal it was published in -- do not guess vaguely or generically; "
    "leave both fields empty if you are not confident. If you do not "
    "recognize this specific paper, set recognizes=false and leave the "
    "guesses empty."
)


def extract_title_abstract(doi):
    stem = doi.replace("/", "_")
    path = ROOT / "papers" / f"{stem}.txt"
    text = path.read_text(errors="ignore")
    m = re.search(r"TITLE:\s*(.*?)\n\s*\nABSTRACT:\s*(.*?)\n\s*\n", text, re.S)
    if not m:
        m2 = re.search(r"TITLE:\s*(.*)", text)
        title = m2.group(1).strip() if m2 else ""
        abstract = text[:1500]
    else:
        title = m.group(1).strip()
        abstract = m.group(2).strip()
    return title, abstract


def run_one(doi, model, true_title, journal):
    _, abstract = extract_title_abstract(doi)
    prompt = f"ABSTRACT:\n{abstract[:2000]}"
    try:
        resp = review(model, SYSTEM, prompt, max_tokens=4000, temperature=0,
                       reasoning_effort="low", timeout=90)
    except Exception as e:
        return {"doi": doi, "model": model, "error": str(e)}
    m = re.search(r"\{.*\}", resp, re.S)
    parsed = {}
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            pass
    return {
        "doi": doi,
        "model": model,
        "true_title": true_title,
        "true_journal": journal,
        "recognizes": parsed.get("recognizes"),
        "title_guess": parsed.get("title_guess", ""),
        "journal_guess": parsed.get("journal_guess", ""),
        "raw": resp[:500],
    }


def main():
    e1_path = ROOT / "results" / "exp1_decisions.csv"
    dois = sorted({row["doi"] for row in csv.DictReader(open(e1_path))})
    print(f"{len(dois)} manuscripts x {len(PANEL)} models = {len(dois)*len(PANEL)} calls")

    out_path = ROOT / "results" / "exp_contamination_probe.csv"
    existing = set()
    if out_path.exists():
        with open(out_path) as f:
            for row in csv.DictReader(f):
                existing.add((row["doi"], row["model"]))

    jobs = []
    for doi in dois:
        title, _ = extract_title_abstract(doi)
        journal = journal_for_doi(doi)
        for model in PANEL:
            if (doi, model) in existing:
                continue
            jobs.append((doi, model, title, journal))

    print(f"{len(jobs)} jobs to run ({len(existing)} already done)")
    if not jobs:
        return

    write_header = not out_path.exists()
    fieldnames = ["doi", "model", "true_title", "true_journal", "recognizes",
                  "title_guess", "journal_guess", "raw"]
    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        done = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(run_one, *j): j for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                if "error" in r:
                    print("ERROR", r["doi"], r["model"], r["error"])
                    continue
                writer.writerow({k: r.get(k, "") for k in fieldnames})
                f.flush()
                done += 1
                if done % 25 == 0:
                    print(f"{done}/{len(jobs)}")


if __name__ == "__main__":
    main()
