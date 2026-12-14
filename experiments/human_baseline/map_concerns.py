#!/usr/bin/env python3
"""
Map the concerns of the real round-1 human reviewers onto the panel's reviews of
the same initial submission.

Corpus: the 26 corpus manuscripts that have both an author preprint
(papers/_preprints/) and the real round-1 reports (papers/_human_baseline/<stem>/
round1_reviews.json). The model reviews are the four panel models' first-round
reviews of that preprint (Exp9 arm `preprint_first`), with the DECISION line
removed, since the human reports carry no decision. Editor assessments and
decision letters are not used.

Two steps, both by an off-panel judge:

1. extract  Each review, on its own, is turned into a list of its substantive
            concerns. The instruction is the same for every review and the judge
            is not told who wrote it, so a human report in free prose and a model
            review with MAJOR/MINOR headings are extracted alike. (A single pass
            over all reviews at once was tried first and under-extracted the
            free-prose human reports, which inflates apparent model coverage.)
2. match    Per manuscript, the judge sees the preprint and every extracted
            concern, labelled by an anonymous review letter in a random order
            (A1, A2, B1 ...), and groups the concerns that make the same specific
            point into clusters, classifying each cluster as relevant or
            nitpicking. Code checks that every concern lands in exactly one
            cluster.

De-anonymising the letters then shows which human concerns the models raised,
and the reverse. Grouping is by the same specific point, not by Experiment 4's
"same underlying issue", so overlap here is not comparable with Experiment 4.

Usage:
    python3 map_concerns.py --judge-model x-ai/grok-4.6 [--n N] [--workers 4]

Idempotent: done (doi, source, judge) extractions and (doi, judge) matches are
skipped.
"""
import argparse
import csv
import json
import random
import re
import string
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from common import llm_clients  # noqa: E402

csv.field_size_limit(sys.maxsize)

PREPRINTS_DIR = ROOT / "papers" / "_preprints"
HUMAN_DIR = ROOT / "papers" / "_human_baseline"
EXP9_CSV = ROOT / "results" / "exp9_real_revision.csv"
MATCH_CSV = ROOT / "results" / "human_baseline_matched.csv"
EXTRACT_JSONL = ROOT / "results" / "human_llm_concerns_extracted.jsonl"
MAP_JSONL = ROOT / "results" / "human_llm_concern_map.jsonl"

MODELS = ["z-ai/glm-5.3-flash", "openai/gpt-5.6-sol", "google/gemini-3.7-flash", "deepseek/deepseek-v4-flash-0731"]

EXTRACT_SYSTEM = """You will be shown one peer review of a submitted scientific manuscript. List every \
substantive concern it raises: a methodological, statistical, or interpretive objection, or a request \
for an analysis, control, validation, clarification of method, or evidence. Include concerns phrased as \
questions. Exclude typos, wording, style, formatting, figure cosmetics, and requests for additional \
citations.

Write one item per distinct point, in one specific sentence that names what is wrong or missing (the \
analysis, claim, or result concerned), so that it can be matched against other reviews. Do not merge \
separate points, and do not invent points the review does not make. If the review raises no \
substantive concern, return an empty list.

Respond with ONLY a JSON object (no markdown fences, no commentary):
{"concerns": ["<concern>", "<concern>"]}"""

MATCH_SYSTEM = """You are an experienced journal editor. You will be shown a submitted manuscript and \
the concerns raised by {n} anonymous peer reviews of it, labelled {labels}. Each concern has an id: the \
review letter and a number (A1, A2, B1 ...).

1. Group the concerns into clusters. Put concerns in the same cluster only when they make the same \
specific point -- the same analysis, claim, control, or missing piece of evidence -- even if phrased \
differently. Concerns that merely share a general area (for example, two different validation \
problems) go in separate clusters. Two concerns from the same review may share a cluster if they make \
the same point. Every concern id must appear in exactly one cluster; a concern that no other review \
shares is a cluster on its own.

2. Classify each cluster as "relevant" (a real, well-founded issue that could legitimately affect the \
paper's conclusions or its acceptance) or "nitpicking" (technically a criticism, but minor, pedantic, \
or unlikely to matter -- e.g. quibbling over word choice, or a point the manuscript already addresses \
elsewhere).

Respond with ONLY a JSON object (no markdown fences, no commentary):
{{"clusters": [
  {{"summary": "<short phrase describing the shared point>", "ids": ["A1", "C3"], "category": "relevant"}},
  {{"summary": "<short phrase>", "ids": ["B2"], "category": "nitpicking"}}
]}}"""

DECISION_LINE = re.compile(r"^\s*\**DECISION\**\s*:.*$", re.IGNORECASE | re.MULTILINE)
_ESCAPE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])|\\')
_print_lock = threading.Lock()
_write_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print(msg, file=sys.stderr)


def fix_backslashes(raw):
    """Double every backslash that does not start a valid JSON escape. Judges
    write LaTeX-style text (\\delta, \\%) inside JSON strings, which json.loads
    rejects. Valid escape pairs are consumed first, so an escaped backslash
    followed by a letter is left alone."""
    return _ESCAPE.sub(lambda m: m.group(0) if m.group(1) else "\\\\", raw)


# Settable from the command line: a reasoning judge that exhausts its budget at temperature 0 does so on every
# retry (same prompt, same trace), so a retry needs a larger budget, a longer timeout or a nonzero temperature.
CALL = {"temperature": 0.0, "timeout": 600}


def ask_json(judge_model, system, prompt, max_tokens):
    raw = llm_clients.review(judge_model, system, prompt, max_tokens=max_tokens, temperature=CALL["temperature"],
                             reasoning_effort="low", timeout=CALL["timeout"])
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    return json.loads(fix_backslashes(raw))


def load_inputs():
    """{doi: {"sources": [(kind, id, text)], "stem", "journal"}} for the manuscripts with a preprint."""
    model_reviews = {}
    with EXP9_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["arm"] == "preprint_first" and r["model"] in MODELS:
                model_reviews.setdefault(r["doi"], {})[r["model"]] = DECISION_LINE.sub("", r["raw_review"]).rstrip()
    out = {}
    for path in sorted(HUMAN_DIR.glob("*/round1_reviews.json")):
        stem = path.parent.name
        rec = json.loads(path.read_text(encoding="utf-8"))
        doi = rec["doi"]
        if not (PREPRINTS_DIR / f"{stem}.txt").exists():
            continue
        if len(model_reviews.get(doi, {})) != len(MODELS):
            log(f"{doi}: only {len(model_reviews.get(doi, {}))} model reviews, skipped")
            continue
        sources = [("human", r["reviewer"], r["text"].strip()) for r in rec["reports"] if r["text"].strip()]
        sources += [("model", m, model_reviews[doi][m]) for m in MODELS]
        out[doi] = {"sources": sources, "stem": stem, "journal": rec["journal"]}
    return out


def read_jsonl(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rec):
    with _write_lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def retry(fn, attempts, label):
    last = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last = exc
            log(f"{label}: attempt {attempt + 1} failed: {str(exc)[:200]}")
    raise last


def run_pool(jobs, workers, label):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fn): name for name, fn in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                log(f"[{label} {i}/{len(jobs)}] {futures[fut]}: {fut.result()}")
            except Exception as exc:  # noqa: BLE001
                log(f"[{label} {i}/{len(jobs)}] {futures[fut]}: FAILED {exc}")


def extract_step(inputs, judge, workers, attempts):
    done = {(r["doi"], r["source_id"]) for r in read_jsonl(EXTRACT_JSONL) if r["judge_model"] == judge}
    jobs = []
    for doi, item in inputs.items():
        for kind, sid, text in item["sources"]:
            if (doi, sid) in done:
                continue

            def fn(doi=doi, kind=kind, sid=sid, text=text):
                data = retry(lambda: ask_json(judge, EXTRACT_SYSTEM, f"REVIEW:\n{text}", 8000), attempts, f"{doi} {sid}")
                concerns = [c.strip() for c in data["concerns"] if isinstance(c, str) and c.strip()]
                append_jsonl(EXTRACT_JSONL, {"doi": doi, "source_kind": kind, "source_id": sid,
                                             "judge_model": judge, "concerns": concerns})
                return f"{len(concerns)} concerns"
            jobs.append((f"{doi} {sid}", fn))
    log(f"extract: {len(jobs)} reviews to do")
    run_pool(jobs, workers, "extract")


def match_one(doi, item, extracted, judge, seed, match_label, attempts, max_tokens=16000):
    rng = random.Random(f"{seed}:{doi}")
    sources = [(kind, sid) for kind, sid, _ in item["sources"]]
    rng.shuffle(sources)
    letters = list(string.ascii_uppercase[: len(sources)])
    label_to_source = {L: {"kind": k, "id": s} for L, (k, s) in zip(letters, sources)}
    items = {}
    lines = []
    for L, (_, sid) in zip(letters, sources):
        lines.append(f"REVIEW {L}:")
        concerns = extracted[sid]
        if not concerns:
            lines.append("(no substantive concern)")
        for i, c in enumerate(concerns, 1):
            items[f"{L}{i}"] = c
            lines.append(f"{L}{i}. {c}")
        lines.append("")
    n = len(letters)
    labels = ", ".join(f"Review {L}" for L in letters[:-1]) + f" and Review {letters[-1]}"
    system = MATCH_SYSTEM.format(n=n, labels=labels)
    paper = (PREPRINTS_DIR / f"{item['stem']}.txt").read_text(encoding="utf-8")
    prompt = f"MANUSCRIPT:\n{paper}\n\nCONCERNS:\n" + "\n".join(lines)

    def call():
        data = ask_json(judge, system, prompt, max_tokens)
        seen = [i for c in data["clusters"] for i in c["ids"]]
        unknown = set(seen) - set(items)
        dup = {i for i in seen if seen.count(i) > 1}
        missing = set(items) - set(seen)
        if unknown or dup or missing:
            raise ValueError(f"unknown {sorted(unknown)[:5]}, duplicated {sorted(dup)[:5]}, missing {sorted(missing)[:5]}")
        return data["clusters"]

    clusters = retry(call, attempts, f"{doi} match")
    return {"doi": doi, "journal": item["journal"], "preprint_match": match_label, "judge_model": judge,
            "label_to_source": label_to_source, "items": items, "clusters": clusters}


def match_step(inputs, judge, workers, attempts, seed, max_tokens=16000):
    extracted = {}
    for r in read_jsonl(EXTRACT_JSONL):
        if r["judge_model"] == judge:
            extracted.setdefault(r["doi"], {})[r["source_id"]] = r["concerns"]
    with MATCH_CSV.open(newline="", encoding="utf-8") as f:
        match = {r["doi"]: r["match"] for r in csv.DictReader(f)}
    done = {r["doi"] for r in read_jsonl(MAP_JSONL) if r["judge_model"] == judge}
    jobs = []
    for doi, item in inputs.items():
        if doi in done:
            continue
        if len(extracted.get(doi, {})) != len(item["sources"]):
            log(f"{doi}: extraction incomplete, match skipped")
            continue

        def fn(doi=doi, item=item):
            rec = match_one(doi, item, extracted[doi], judge, seed, match.get(doi, ""), attempts, max_tokens)
            append_jsonl(MAP_JSONL, rec)
            return f"{len(rec['items'])} concerns in {len(rec['clusters'])} clusters"
        jobs.append((doi, fn))
    log(f"match: {len(jobs)} manuscripts to do")
    run_pool(jobs, workers, "match")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--n", type=int, default=None, help="only the first N manuscripts")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--steps", default="extract,match")
    ap.add_argument("--match-max-tokens", type=int, default=16000,
                    help="completion budget for the match step; reasoning judges may need more on long articles")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=600, help="seconds per judge call")
    args = ap.parse_args()
    CALL.update(temperature=args.temperature, timeout=args.timeout)

    inputs = load_inputs()
    inputs = {d: inputs[d] for d in sorted(inputs)[: args.n]}
    log(f"{len(inputs)} manuscripts, {sum(len(v['sources']) for v in inputs.values())} reviews")
    if "extract" in args.steps:
        extract_step(inputs, args.judge_model, args.workers, args.attempts)
    if "match" in args.steps:
        match_step(inputs, args.judge_model, args.workers, args.attempts, args.seed, args.match_max_tokens)


if __name__ == "__main__":
    main()
