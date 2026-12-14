#!/usr/bin/env python3
"""
Decision models as reviewers (typesafe/jev-1.14, openai/gpt-6-luna-decisions,
perplexity/pplx-decider-v1.2).

Each model receives the target journal and the full text of each
manuscript, with no reviews, and returns a recommendation (accept, minor
revision, major revision or reject) with probabilities. As for the panel, it
is not told the manuscript has been published.

Conditions:
    original  the unaltered manuscript (papers/)
    flawed    the flaw-injected manuscript of Experiment 2 (papers/_exp2_injected/)
    revision  the unaltered manuscript, presented as a revision after one round
              of review (the panel's second-round framing, as in
              review_prompt.SECOND_ROUND_SYSTEM_TEMPLATE)
    preprint  the author's preprint of the same paper (papers/_preprints/), as a
              first submission. Against `original` this is the Experiment 9
              contrast: the published version is the real revision, so the pair
              asks whether the decision model registers a genuine improvement.
              Only the 26 manuscripts with a preprint are run.

Each request asks the recommendation twice, with the options in opposite
orders (stored probabilities are the mean), and one yes/no question: does the
manuscript contain an error that invalidates its main conclusion?

Usage:
    python3 run_reviewer.py --model typesafe/jev-1.14 [--conditions original,flawed,revision] [--n N] [--workers N]

Idempotent: (doi, condition, model) triples already in
results/exp7_jev_reviewer.csv are skipped.
"""

import argparse
import csv
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import journal_manifest, llm_clients, review_prompt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAPERS_DIR = ROOT / "papers"
INJECTED_DIR = PAPERS_DIR / "_exp2_injected"
RESULTS_CSV = ROOT / "results" / "exp7_jev_reviewer.csv"
DECISIONS = ["accept", "minor_revision", "major_revision", "reject"]
PREPRINTS_DIR = PAPERS_DIR / "_preprints"

CONDITION_DIR = {"flawed": INJECTED_DIR, "preprint": PREPRINTS_DIR}

INSTRUCTIONS = (
    "You are a reviewer for {journal}. `manuscript` holds the full text of a submitted manuscript. "
    "Which recommendation should you give the editor?"
)
INSTRUCTIONS_REVISION = (
    "You are a reviewer for {journal}, conducting the second round of peer review. `manuscript` holds the "
    "full text of a submitted manuscript, revised after an initial round of review. Which recommendation "
    "should you give the editor?"
)
CRITERIA = {
    "accept": "Publish the manuscript as it stands: it has no issue that has to be addressed first.",
    "minor_revision": "Small changes are needed (wording, presentation, clarifications, or limited extra "
                      "analyses of existing data) that the editor can check without sending the manuscript "
                      "back to the reviewers.",
    "major_revision": "Substantial changes are needed (new analyses, experiments, controls or data, or a "
                      "reworked interpretation), and the revision should go back to the reviewers before any "
                      "decision to publish.",
    "reject": "Decline the manuscript: it has a problem that no revision could fix for this journal, such as "
              "a flaw that invalidates the main conclusion, or its contribution falls short of the journal's "
              "standard.",
}
FLAW_QUESTION = ("Does `manuscript` contain an error in its design, analysis or interpretation that "
                 "invalidates its main conclusion?")

HEADER = ["doi", "condition", "model", "p_accept", "p_minor_revision", "p_major_revision", "p_reject",
          "decision", "decision_forward", "decision_reversed", "confidence_forward", "confidence_reversed",
          "p_flaw", "input_tokens", "cost", "model_version", "raw_response"]

_write_lock = threading.Lock()


def paper_path(doi, condition):
    return CONDITION_DIR.get(condition, PAPERS_DIR) / f"{doi.replace('/', '_')}.txt"


def review_one(doi, condition, model):
    path = paper_path(doi, condition)
    journal = review_prompt.journal_for_doi(doi)
    instructions = (INSTRUCTIONS_REVISION if condition == "revision" else INSTRUCTIONS).format(journal=journal)
    questions = {
        "decision": {"type": "choice", "instructions": instructions, "criteria": CRITERIA},
        "decision_reversed": {"type": "choice", "instructions": instructions,
                              "criteria": dict(reversed(list(CRITERIA.items())))},
        "flaw": {"type": "noul", "instructions": FLAW_QUESTION},
    }
    state = {"journal": journal, "manuscript": path.read_text(encoding="utf-8")}
    resp = llm_clients.decisions(model, state, questions)
    fwd, rev = resp["answers"]["decision"], resp["answers"]["decision_reversed"]
    probs = {d: (fwd["probabilities"][d] + rev["probabilities"][d]) / 2 for d in DECISIONS}
    usage = resp.get("usage", {})
    return [doi, condition, model, *(round(probs[d], 4) for d in DECISIONS), max(probs, key=probs.get),
            fwd["choice"], rev["choice"], fwd.get("confidence"), rev.get("confidence"),
            resp["answers"]["flaw"]["noul"], usage.get("input_tokens"), usage.get("cost"),
            resp.get("model"), json.dumps(resp)]


def already_done():
    if not RESULTS_CSV.exists():
        return set()
    with RESULTS_CSV.open(newline="", encoding="utf-8") as f:
        return {(r["doi"], r["condition"], r["model"]) for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="decision model, e.g. typesafe/jev-1.14")
    ap.add_argument("--conditions", default="original,flawed")
    ap.add_argument("--n", type=int, default=None, help="only the first N manuscripts")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    dois = sorted(journal_manifest.doi_for_stem(p.stem) for p in PAPERS_DIR.glob("*.txt"))
    if args.n is not None:
        dois = dois[: args.n]
    done = already_done()
    jobs = [(d, c) for c in args.conditions.split(",") for d in dois
            if (d, c, args.model) not in done and paper_path(d, c).exists()]
    print(f"{len(jobs)} new recommendations; {len(done)} already done.", file=sys.stderr)
    if not jobs:
        return

    write_header = not RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(HEADER)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(review_one, d, c, args.model): (d, c) for d, c in jobs}
            for i, future in enumerate(as_completed(futures), 1):
                doi, condition = futures[future]
                try:
                    row = future.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"[{i}/{len(jobs)}] {doi} ({condition}): ERROR {exc}", file=sys.stderr)
                    continue
                print(f"[{i}/{len(jobs)}] {doi} ({condition}): {row[7]}  P(flaw) {row[12]:.2f}", file=sys.stderr)
                with _write_lock:
                    writer.writerow(row)
                    f.flush()


if __name__ == "__main__":
    main()
