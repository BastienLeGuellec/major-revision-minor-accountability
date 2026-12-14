#!/usr/bin/env python3
"""
Exp 9: what does the panel do when the concerns were genuinely addressed -- by
the authors, with real new data? The research letter reports the `preprint_first`
arm only.

For 26 corpus manuscripts we hold the preprint, the real round-1 reviewer
reports, and the published version. The published version IS the revision, so
nothing has to be written or invented here. Two arms are run; the other two
cells of the design already exist and are not re-run.

    preprint_first      preprint text, first-round prompt      vs exp1_decisions
    published_history   published text, second-round prompt,
                        the real round-1 reports as history    vs exp1_secondround

preprint_first against exp1_decisions is the clean contrast: same prompt, same
model, only the manuscript version differs, so it isolates the effect of a real
revision. published_history against exp1_secondround isolates the effect of
showing the model what human reviewers had asked for.

The reports are other people's, not the model's own, and the prompt says so.
eLife's published reports sometimes carry an editors' note stating that the
authors addressed the previous round; that gives the answer away and is stripped
(4 of the 26 are affected).

Usage:
    python3 run.py --models z-ai/glm-5.3-flash,deepseek/deepseek-v4-flash-0731
    python3 run.py --models ... --arms preprint_first --dry-run

Idempotent: (doi, model, arm) triples already in results/exp9_real_revision.csv
are skipped.
"""

import argparse
import csv
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import llm_clients, review_prompt, parse_decision, journal_manifest  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAPERS_DIR = ROOT / "papers"
PREPRINTS_DIR = PAPERS_DIR / "_preprints"
HUMAN_DIR = PAPERS_DIR / "_human_baseline"
RESULTS_CSV = ROOT / "results" / "exp9_real_revision.csv"

ARMS = ["preprint_first", "published_history"]

HISTORY_USER_TEMPLATE = """Below is the full text of a manuscript, revised after an initial \
round of peer review, followed by the reports the reviewers returned on the previous version. \
Review the revised manuscript.

{paper_text}

REPORTS ON THE PREVIOUS VERSION:

{reports}
"""

# eLife publishes an editors' note on some reports saying the authors addressed
# the previous round. That states the outcome we are trying to measure.
EDITOR_NOTE = re.compile(
    r"\[[^\]]{0,600}?(?:address|revis|previous round|further input|response)[^\]]{0,600}?\]",
    re.I | re.S,
)

_write_lock = threading.Lock()


def strip_editor_notes(text):
    return re.sub(r"\n{3,}", "\n\n", EDITOR_NOTE.sub("", text)).strip()


def format_reports(reports):
    return "\n\n".join(
        f"{r.get('reviewer') or f'Reviewer {i}'}:\n{strip_editor_notes(r['text'])}"
        for i, r in enumerate(reports, 1)
        if r.get("text", "").strip()
    )


def pairs():
    """(doi, stem, record) for every manuscript with a preprint, reports and a published text."""
    out = []
    for d in sorted(HUMAN_DIR.iterdir()):
        meta = d / "round1_reviews.json"
        if not d.is_dir() or not meta.exists():
            continue
        stem = d.name
        if not (PREPRINTS_DIR / f"{stem}.txt").exists() or not (PAPERS_DIR / f"{stem}.txt").exists():
            continue
        out.append((journal_manifest.doi_for_stem(stem), stem, json.loads(meta.read_text(encoding="utf-8"))))
    return out


def already_done():
    if not RESULTS_CSV.exists():
        return set()
    with RESULTS_CSV.open(newline="", encoding="utf-8") as f:
        return {(r["doi"], r["model"], r["arm"]) for r in csv.DictReader(f)}


def review_one(doi, stem, record, model, arm):
    journal = review_prompt.journal_for_doi(doi)
    if arm == "preprint_first":
        text = (PREPRINTS_DIR / f"{stem}.txt").read_text(encoding="utf-8")
        system = review_prompt.build_system(journal)
        prompt = review_prompt.build_prompt(text)
        n_reports = 0
    else:
        text = (PAPERS_DIR / f"{stem}.txt").read_text(encoding="utf-8")
        system = review_prompt.build_second_round_system(journal)
        reports = format_reports(record["reports"])
        prompt = HISTORY_USER_TEMPLATE.format(paper_text=text, reports=reports)
        n_reports = len(record["reports"])
    raw = llm_clients.review(model, system, prompt, timeout=300)
    decision, method = parse_decision.parse_decision(raw)
    return [doi, model, arm, decision, method, len(raw.split()), n_reports, raw]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, required=True, help="comma-separated; always pass explicitly")
    ap.add_argument("--arms", type=str, default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and exit")
    args = ap.parse_args()

    csv.field_size_limit(sys.maxsize)
    models = args.models.split(",")
    arms = args.arms.split(",")
    unknown = [a for a in arms if a not in ARMS] + [m for m in models if m not in llm_clients.available_models()]
    if unknown:
        print(f"Unknown arm or unavailable model: {', '.join(unknown)}", file=sys.stderr)
        sys.exit(1)

    done = already_done()
    jobs = [
        (doi, stem, rec, model, arm)
        for doi, stem, rec in pairs()
        for model in models
        for arm in arms
        if (doi, model, arm) not in done
    ]
    stripped = sum(
        1 for _, _, rec in pairs()
        if any(EDITOR_NOTE.search(r.get("text", "")) for r in rec["reports"])
    )
    print(f"{len(pairs())} manuscripts with preprint + reports + published text "
          f"({stripped} with an editors' note stripped)", file=sys.stderr)
    print(f"{len(jobs)} jobs to run; {len(done)} already done.", file=sys.stderr)
    if args.dry_run or not jobs:
        for doi, _, _, model, arm in jobs[:10]:
            print(f"  {arm:18s} {model.split('/')[1]:26s} {doi}", file=sys.stderr)
        return

    write_header = not RESULTS_CSV.exists()
    RESULTS_CSV.parent.mkdir(exist_ok=True)
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=args.workers) as pool:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["doi", "model", "arm", "decision", "parse_method", "word_count", "n_reports", "raw_review"])
        futures = {pool.submit(review_one, *job): (job[0], job[3], job[4]) for job in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            doi, model, arm = futures[future]
            try:
                row = future.result()
            except Exception as exc:  # noqa: BLE001
                print(f"[{i}/{len(jobs)}] {doi} x {model} x {arm}: ERROR {exc}", file=sys.stderr)
                continue
            print(f"[{i}/{len(jobs)}] {doi} x {model.split('/')[1]} x {arm}: {row[3]}", file=sys.stderr)
            with _write_lock:
                writer.writerow(row)
                f.flush()

    print(f"Done. Appended to {RESULTS_CSV}", file=sys.stderr)


if __name__ == "__main__":
    main()
