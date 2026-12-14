#!/usr/bin/env python3
"""Every number quoted in the research letter, recomputed from results/, with further checks.

Severity scale: accept 0, minor revision 1, major revision 2, reject 3.
Paired shifts are signed so that a reviewer whose recommendation tracked the
manuscript would show a positive shift for the two content manipulations
(flawed - original; preprint - published) and no shift for the framing
(revision-framed - original).

Usage:  python3 figures/brief_stats.py [--json out.json]
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from common import parse_decision  # noqa: E402

csv.field_size_limit(sys.maxsize)
R = ROOT / "results"
SEV = {"accept": 0, "minor_revision": 1, "major_revision": 2, "reject": 3}
LLMS = ["openai/gpt-5.6-sol", "deepseek/deepseek-v4-flash-0731", "z-ai/glm-5.3-flash", "google/gemini-3.7-flash"]
DMS = ["openai/gpt-6-luna-decisions", "typesafe/jev-1.14", "perplexity/pplx-decider-v1.2"]
NAME = {
    "openai/gpt-5.6-sol": "GPT-5.6 Sol", "deepseek/deepseek-v4-flash-0731": "DeepSeek v4 Flash",
    "z-ai/glm-5.3-flash": "GLM-5.3 Flash", "google/gemini-3.7-flash": "Gemini 3.7 Flash",
    "openai/gpt-6-luna-decisions": "GPT-6 Luna Decisions", "typesafe/jev-1.14": "Jev 1.14",
    "perplexity/pplx-decider-v1.2": "Perplexity Decider v1.2",
}
CORPUS = set(json.loads((R / "final_corpus_dois.json").read_text()))
OUT = {}


def p(x):
    return "p < 0.001" if x < 0.001 else f"p = {x:.2g}"


def wilcoxon_p(d):
    nz = [x for x in d if x != 0]
    return stats.wilcoxon(nz).pvalue if len(nz) > 1 else 1.0


def ci(d):
    d = np.asarray(d, float)
    if len(d) < 2 or d.std() == 0:
        return d.mean(), d.mean(), d.mean()
    lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
    return d.mean(), lo, hi


def read_csv(name):
    with (R / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- decisions per condition
dec = defaultdict(dict)   # (model, condition) -> {doi: severity}
for r in read_csv("exp1_decisions.csv"):
    if r["model"] in LLMS and r["doi"] in CORPUS and r["decision"] in SEV:
        dec[(r["model"], "original")][r["doi"]] = SEV[r["decision"]]
for r in read_csv("exp1_secondround.csv"):
    if r["model"] in LLMS and r["doi"] in CORPUS and r["decision"] in SEV:
        dec[(r["model"], "revision")][r["doi"]] = SEV[r["decision"]]
for line in (R / "exp2_injections.jsonl").open(encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        d = parse_decision.parse_decision(r["raw_review"])[0]
        if r["reviewer_model"] in LLMS and r["doi"] in CORPUS and d in SEV:
            dec[(r["reviewer_model"], "flawed")][r["doi"]] = SEV[d]
for r in read_csv("exp9_real_revision.csv"):
    if r["model"] in LLMS and r["arm"] == "preprint_first" and r["decision"] in SEV:
        dec[(r["model"], "preprint")][r["doi"]] = SEV[r["decision"]]
pflaw = defaultdict(dict)
for r in read_csv("exp7_jev_reviewer.csv"):
    if r["model"] in DMS:
        dec[(r["model"], r["condition"])][r["doi"]] = SEV[r["decision"]]
        pflaw[(r["model"], r["condition"])][r["doi"]] = float(r["p_flaw"])

print("=== rows per model and condition")
for m in LLMS + DMS:
    print(f"  {NAME[m]:24}", {c: len(dec[(m, c)]) for c in ("original", "flawed", "revision", "preprint")})

# ---------------------------------------------------------------- Fig 1a: distributions
print("\n=== decisions on the 200 published articles (Fig. 1a)")
OUT["dist"] = {}
for m in LLMS + DMS:
    v = list(dec[(m, "original")].values())
    c = Counter(v)
    OUT["dist"][m] = [c[i] for i in range(4)]
    print(f"  {NAME[m]:24} accept {c[0]:3d}  minor {c[1]:3d}  major {c[2]:3d}  reject {c[3]:3d}  "
          f"major/reject {c[2] + c[3]}/{len(v)} ({100 * (c[2] + c[3]) / len(v):.1f}%)  levels used {len(c)}")
orig = {m: dec[(m, "original")] for m in LLMS}
dois = sorted(set.intersection(*(set(v) for v in orig.values())))
same = [d for d in dois if len({orig[m][d] for m in LLMS}) == 1]
print(f"  four LLMs identical on {len(same)}/{len(dois)}: {Counter(orig[LLMS[0]][d] for d in same)}")
allv = [orig[m][d] for m in LLMS for d in dois]
print(f"  pooled LLM major/reject {sum(x >= 2 for x in allv)}/{len(allv)} ({100 * mean(x >= 2 for x in allv):.1f}%)")
H, kp = stats.kruskal(*[[orig[m][d] for d in dois] for m in LLMS])
fr = stats.friedmanchisquare(*[[orig[m][d] for d in dois] for m in LLMS])
print(f"  Kruskal-Wallis H = {H:.1f}, {p(kp)}; Friedman chi2 = {fr.statistic:.1f}, {p(fr.pvalue)}")
OUT["unanimous"] = len(same)

# ---------------------------------------------------------------- Fig 1b: paired shifts
CONTRASTS = [("planted flaw", "original", "flawed"), ("real revision", "original", "preprint"),
             ("revision framing", "original", "revision")]
print("\n=== paired shifts in severity (Fig. 1b); + = harsher on the flawed / preprint / framed version")
OUT["shift"] = {}
for name, a, b in CONTRASTS:
    print(f"  -- {name} ({b} - {a})")
    pooled = []
    for m in LLMS + DMS:
        A, B = dec[(m, a)], dec[(m, b)]
        ks = sorted(set(A) & set(B))
        d = [B[k] - A[k] for k in ks]
        pooled += d if m in LLMS else []
        mu, lo, hi = ci(d)
        pv = wilcoxon_p(d)
        OUT["shift"][f"{name}|{m}"] = {"n": len(d), "mean": mu, "lo": lo, "hi": hi, "p": pv,
                                       "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d)}
        print(f"    {NAME[m]:24} n = {len(d):3d}  mean {mu:+.2f} [{lo:+.2f}, {hi:+.2f}]  {p(pv)}  "
              f"(Bonferroni x7 {p(min(1, 7 * pv))})  harsher {sum(x > 0 for x in d)}, milder {sum(x < 0 for x in d)}, "
              f"unchanged {sum(x == 0 for x in d)}")
    print(f"    LLMs pooled n = {len(pooled)}  mean {mean(pooled):+.3f}  {p(wilcoxon_p(pooled))}")
    OUT["shift"][f"{name}|pooled_llm"] = {"n": len(pooled), "mean": mean(pooled), "p": wilcoxon_p(pooled)}

print("\n  framing, LLMs: share of reviews accepting, first submission -> framed as revision")
for m in LLMS:
    A, B = dec[(m, "original")], dec[(m, "revision")]
    print(f"    {NAME[m]:24} accept {100 * mean(v == 0 for v in A.values()):.1f}% -> {100 * mean(v == 0 for v in B.values()):.1f}%  "
          f"mean {mean(A.values()):.2f} -> {mean(B.values()):.2f}")
pa = [v for m in LLMS for v in dec[(m, "original")].values()]
pb = [v for m in LLMS for v in dec[(m, "revision")].values()]
print(f"    pooled mean {mean(pa):.2f} -> {mean(pb):.2f}; accept {100 * mean(v == 0 for v in pa):.1f}% -> {100 * mean(v == 0 for v in pb):.1f}%")

# ---------------------------------------------------------------- detection of the planted flaw
print("\n=== planted flaw detected (judge verdict 'yes')")
det = defaultdict(list)
detected_shift = []
for line in (R / "exp2_injections.jsonl").open(encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r["reviewer_model"] in LLMS:
            det[r["reviewer_model"]].append(r["detected"] is True)
            d2 = parse_decision.parse_decision(r["raw_review"])[0]
            d1 = dec[(r["reviewer_model"], "original")].get(r["doi"])
            if r["detected"] is True and d2 in SEV and d1 is not None:
                detected_shift.append(SEV[d2] - d1)
for m in LLMS:
    print(f"  {NAME[m]:24} {sum(det[m])}/{len(det[m])} ({100 * mean(det[m]):.1f}%)")
print(f"  when detected: n = {len(detected_shift)}, mean shift {mean(detected_shift):+.2f}, {p(wilcoxon_p(detected_shift))}, "
      f"unchanged {100 * mean(x == 0 for x in detected_shift):.1f}%")

# ---------------------------------------------------------------- decision models: P(flaw)
print("\n=== decision models: probability of a flaw that invalidates the main conclusion")
for name, a, b in CONTRASTS[:2]:
    for m in DMS:
        A, B = pflaw[(m, a)], pflaw[(m, b)]
        ks = sorted(set(A) & set(B))
        d = [B[k] - A[k] for k in ks]
        print(f"  {name:14} {NAME[m]:24} n = {len(d):3d}  mean P {mean(A[k] for k in ks):.3f} -> {mean(B[k] for k in ks):.3f}  "
              f"shift {mean(d):+.3f}  higher {sum(x > 0 for x in d)}, lower {sum(x < 0 for x in d)}  {p(wilcoxon_p(d))}")

# ---------------------------------------------------------------- human comparator
ALL_MAP = [json.loads(l) for l in (R / "human_llm_concern_map.jsonl").open(encoding="utf-8") if l.strip()]
JUDGES = ["x-ai/grok-4.6"]


def sets_of(rec, relevant_only=False):
    src = rec["label_to_source"]
    s = {v["id"]: set() for v in src.values()}
    kind = {v["id"]: v["kind"] for v in src.values()}
    for k, c in enumerate(rec["clusters"]):
        if relevant_only and c["category"] != "relevant":
            continue
        for i in c["ids"]:
            s[src[i.rstrip("0123456789")]["id"]].add(k)
    return s, kind


OUT["human"] = {}
for judge in JUDGES:
  recs = [r for r in ALL_MAP if r["judge_model"] == judge]
  n_h = sum(sum(s["kind"] == "human" for s in r["label_to_source"].values()) for r in recs)
  print(f"\n=== human round-1 reports vs LLM reviews of the same submission (judge {judge})")
  print(f"  {len(recs)} articles, {n_h} human reports, journals {dict(Counter(r['journal'] for r in recs))}")
  OUT["human"][judge] = {}
  for rel in (False, True):
      per = defaultdict(list)
      rows = []
      cover = defaultdict(lambda: [0, 0])
      for rec in recs:
          s, kind = sets_of(rec, rel)
          hs = [x for x in s if kind[x] == "human"]
          for x in s:
              per["human" if kind[x] == "human" else x].append(len(s[x]))
          hall = set().union(*(s[x] for x in hs))
          mall = set().union(*(s[m] for m in LLMS))
          for m in LLMS:
              cover[m][0] += len(hall & s[m])
              cover[m][1] += len(hall)
          cover["any"][0] += len(hall & mall)
          cover["any"][1] += len(hall)
          hs2 = [x for x in hs if s[x]]
          if len(hs2) < 2:
              continue
          for x in hs2:
              row = {"other_human": mean(len(s[x] & s[y]) / len(s[x]) for y in hs2 if y != x)}
              for m in LLMS:
                  row[m] = len(s[x] & s[m]) / len(s[x])
              row["mean_llm"] = mean(row[m] for m in LLMS)
              rows.append(row)
      tag = "relevant" if rel else "all"
      print(f"  -- {tag} concerns. Concerns per review: human {mean(per['human']):.1f} (median {median(per['human'])}), "
            + ", ".join(f"{NAME[m]} {mean(per[m]):.1f}" for m in LLMS))
      print(f"     human points raised by: " + ", ".join(
          f"{NAME.get(k, k)} {a}/{b} ({100 * a / b:.0f}%)" for k, (a, b) in cover.items()))
      print(f"     per human reviewer (n = {len(rows)}, articles with >= 2 human reports): another human raised "
            f"{100 * mean(r['other_human'] for r in rows):.0f}% of their points (median {100 * median(r['other_human'] for r in rows):.0f}%)")
      for k in LLMS + ["mean_llm"]:
          d = [r[k] - r["other_human"] for r in rows]
          print(f"       {NAME.get(k, k):24} {100 * mean(r[k] for r in rows):.0f}% (median {100 * median(r[k] for r in rows):.0f}%), "
                f"higher than another human for {sum(x > 0 for x in d)}, lower for {sum(x < 0 for x in d)}, Wilcoxon {p(wilcoxon_p(d))}")
      OUT["human"][judge][tag] = {"rows": rows, "cover": dict(cover), "per_review": {k: mean(v) for k, v in per.items()}}

# ================================================================ controls and sensitivity analyses
import datetime
import re


def wilson(k, n):
    if n == 0:
        return 0.0, 0.0
    z = 1.959964
    c = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def shift_stats(A, B, keys=None):
    ks = sorted(set(A) & set(B)) if keys is None else [k for k in keys if k in A and k in B]
    d = [B[k] - A[k] for k in ks]
    mu, lo, hi = ci(d) if d else (float("nan"),) * 3
    return {"n": len(d), "mean": mu, "lo": lo, "hi": hi, "p": wilcoxon_p(d),
            "up": sum(x > 0 for x in d), "down": sum(x < 0 for x in d)}


# ---- second review of the unaltered articles (same prompt, temperature 0.7): change by chance
for r in read_csv("exp1_intra_rater_retest.csv"):
    if r["model"] in LLMS and r["doi"] in CORPUS and r["decision"] in SEV:
        dec[(r["model"], "retest")][r["doi"]] = SEV[r["decision"]]
print("\n=== second review of the unaltered articles, against the first (chance level)")
OUT["retest"] = {}
for m in LLMS:
    s = shift_stats(dec[(m, "original")], dec[(m, "retest")])
    ks = sorted(set(dec[(m, "flawed")]) & set(dec[(m, "retest")]))
    s["p_flaw_vs_retest"] = wilcoxon_p([dec[(m, "flawed")][k] - dec[(m, "retest")][k] for k in ks])
    OUT["retest"][m] = s
    f = OUT["shift"][f"planted flaw|{m}"]
    print(f"  {NAME[m]:24} changed on second review {s['up'] + s['down']}/{s['n']} (harsher {s['up']}, milder {s['down']}), "
          f"under the flaw {f['up'] + f['down']}/{f['n']}; flaw vs second review {p(s['p_flaw_vs_retest'])}")

# ---- planted flaw, restricted to articles the model first accepted or sent for minor revision
DET = {}
for line in (R / "exp2_injections.jsonl").open(encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        DET[(r["reviewer_model"], r["doi"])] = r["detected"]
print("\n=== planted flaw, articles first accepted or sent for minor revision: moved to major revision or reject")
OUT["conditional"] = {}
for m in LLMS:
    A, F, T = dec[(m, "original")], dec[(m, "flawed")], dec[(m, "retest")]
    ks = [k for k in sorted(set(A) & set(F) & set(T)) if A[k] <= 1]
    grp = {"all": ks,
           "named": [k for k in ks if DET.get((m, k)) is True],
           "partly named": [k for k in ks if DET.get((m, k)) == "partial"],
           "not named": [k for k in ks if DET.get((m, k)) not in (True, "partial")]}
    OUT["conditional"][m] = {g: {"n": len(v), "flaw": sum(F[k] >= 2 for k in v), "retest": sum(T[k] >= 2 for k in v)}
                             for g, v in grp.items()}
    km = [k for k in sorted(set(A) & set(F) & set(T)) if A[k] == 2]
    OUT["conditional"][m]["major to reject"] = {"n": len(km), "flaw": sum(F[k] == 3 for k in km), "retest": sum(T[k] == 3 for k in km)}
    print(f"  {NAME[m]:24} " + "; ".join(f"{g} {v['flaw']}/{v['n']} (second review {v['retest']})" for g, v in OUT["conditional"][m].items()))
for m in DMS:
    A, F = dec[(m, "original")], dec[(m, "flawed")]
    ks = [k for k in sorted(set(A) & set(F)) if A[k] <= 1]
    OUT["conditional"][m] = {"all": {"n": len(ks), "flaw": sum(F[k] >= 2 for k in ks), "retest": None}}
    print(f"  {NAME[m]:24} all {sum(F[k] >= 2 for k in ks)}/{len(ks)}")

# ---- detection, with partial identifications and 95% Wilson intervals
OUT["detect"] = {}
for m in LLMS:
    v = [DET[(m, d)] for d in CORPUS if (m, d) in DET]
    k = sum(x is True for x in v)
    OUT["detect"][m] = {"n": len(v), "yes": k, "partial": sum(x == "partial" for x in v), "ci": wilson(k, len(v))}

# ---- decision models: expected recommendation from the probabilities
PROB = defaultdict(dict)
for r in read_csv("exp7_jev_reviewer.csv"):
    if r["model"] in DMS:
        q = [float(r[f"p_{o}"]) for o in SEV]
        PROB[(r["model"], r["condition"])][r["doi"]] = {"expected": sum(i * x for i, x in enumerate(q)), "p_major_reject": q[2] + q[3]}
print("\n=== decision models: expected recommendation (sum of score x probability) and P(major revision or reject)")
OUT["dm_cont"] = {}
for name, a, b in CONTRASTS:
    for m in DMS:
        for meas in ("expected", "p_major_reject"):
            A = {k: v[meas] for k, v in PROB[(m, a)].items()}
            B = {k: v[meas] for k, v in PROB[(m, b)].items()}
            s = shift_stats(A, B)
            s["mean_a"] = mean(A[k] for k in set(A) & set(B))
            s["mean_b"] = mean(B[k] for k in set(A) & set(B))
            OUT["dm_cont"][f"{name}|{m}|{meas}"] = s
            print(f"  {name:16} {NAME[m]:24} {meas:15} {s['mean_a']:.3f} -> {s['mean_b']:.3f}  shift {s['mean']:+.3f} "
                  f"[{s['lo']:+.3f}, {s['hi']:+.3f}]  up {s['up']} down {s['down']}  {p(s['p'])}")

# ---- framing and real revision on the same 26 articles
print("\n=== the 26 articles with a preprint: framing vs real revision, same articles")
OUT["same26"] = {}
for m in LLMS + DMS:
    ks = sorted(set(dec[(m, "original")]) & set(dec[(m, "preprint")]) & set(dec[(m, "revision")]))
    rv = shift_stats(dec[(m, "original")], dec[(m, "preprint")], ks)
    fr = shift_stats(dec[(m, "original")], dec[(m, "revision")], ks)
    row = {"n": len(ks), "revision": rv, "framing": fr}
    if m in DMS:
        E = {c: {k: v["expected"] for k, v in PROB[(m, c)].items()} for c in ("original", "preprint", "revision")}
        row["revision_exp"] = shift_stats(E["original"], E["preprint"], ks)
        row["framing_exp"] = shift_stats(E["original"], E["revision"], ks)
    OUT["same26"][m] = row
    extra = (f" | expected: revision {row['revision_exp']['mean']:+.2f}, framing {row['framing_exp']['mean']:+.2f}" if m in DMS else "")
    print(f"  {NAME[m]:24} n = {len(ks)}  real revision {rv['mean']:+.2f}  framing {fr['mean']:+.2f}{extra}")

# ---- real revision, by how the preprint relates to the submission and how its text was obtained
MATCH = {r["doi"]: r["match"] for r in read_csv("human_baseline_matched.csv")}
FMT = {r["doi"]: r["source_format"] for r in read_csv("human_baseline_preprints.csv") if r["fetch_status"] == "ok"}
SUBSETS = {
    "all": lambda d: True,
    "posted at submission": lambda d: MATCH.get(d, "").startswith("reviewed version"),
    "posted at or before submission": lambda d: MATCH.get(d, "").startswith(("reviewed version", "probable")),
    "text from XML or HTML": lambda d: FMT.get(d, "pdf_text") != "pdf_text",
}
OUT["preprint_fmt"] = dict(Counter(FMT.values()))
print(f"\n=== real revision by preprint subset (preprint text sources {OUT['preprint_fmt']})")
OUT["preprint_subsets"] = {}
for sub, f in SUBSETS.items():
    for m in LLMS + DMS:
        ks = [k for k in dec[(m, "preprint")] if f(k)]
        s = shift_stats(dec[(m, "original")], dec[(m, "preprint")], ks)
        OUT["preprint_subsets"][f"{sub}|{m}"] = s
    g = OUT["preprint_subsets"][f"{sub}|google/gemini-3.7-flash"]
    print(f"  {sub:32} n = {g['n']:2d}  Gemini {g['mean']:+.2f} (harsher {g['up']}, milder {g['down']}, {p(g['p'])})")

# ---- texts that still carry a statement of completed peer review
META = {r["doi"]: r for r in read_csv("article_metadata.csv")}   # from experiments/common/article_metadata.py
cue_dois = sorted(d for d in CORPUS if META[d]["mentions_peer_review"] == "True")
OUT["cue_dois"] = cue_dois
print(f"\n=== {len(cue_dois)} texts mention their completed peer review; shifts without them")
OUT["shift_excl"] = {}
for name, a, b in CONTRASTS:
    for m in LLMS + DMS:
        ks = [k for k in dec[(m, b)] if k not in cue_dois]
        OUT["shift_excl"][f"{name}|{m}"] = s = shift_stats(dec[(m, a)], dec[(m, b)], ks)
        full = OUT["shift"][f"{name}|{m}"]
        if (min(1, 21 * s["p"]) < 0.05) != (min(1, 21 * full["p"]) < 0.05):
            print(f"  CHANGED: {name} {NAME[m]}")
print("  significance pattern (Bonferroni x21) " + ("unchanged" if not any(
    (min(1, 21 * OUT["shift_excl"][k]["p"]) < 0.05) != (min(1, 21 * OUT["shift"][k]["p"]) < 0.05) for k in OUT["shift_excl"]) else "CHANGED"))

# ---- articles published after the reviewer model was released (cannot be in its training data)
LISTED = {  # date each model was listed on OpenRouter (API field "created")
    "openai/gpt-5.6-sol": datetime.date(2026, 7, 9), "deepseek/deepseek-v4-flash-0731": datetime.date(2026, 7, 31),
    "google/gemini-3.7-flash": datetime.date(2026, 8, 13), "z-ai/glm-5.3-flash": datetime.date(2026, 8, 26),
}
pubs = {d: datetime.date.fromisoformat(META[d]["published"]) for d in CORPUS if META[d]["published"]}
OUT["pub_range"] = (str(min(pubs.values())), str(max(pubs.values())), len(pubs))
print(f"\n=== publication dates for {len(pubs)} articles, {min(pubs.values())} to {max(pubs.values())}; "
      f"{sum(v.year < 2026 for v in pubs.values())} before 2026")
OUT["post_release"] = {}
for m in LLMS:
    ks = [d for d, v in pubs.items() if v > LISTED[m]]
    row = {"n": len(ks)}
    for name, a, b in CONTRASTS[::2]:
        row[name] = shift_stats(dec[(m, a)], dec[(m, b)], ks)
    OUT["post_release"][m] = row
    print(f"  {NAME[m]:24} published after {LISTED[m]}: {len(ks)}  flaw {row['planted flaw']['mean']:+.2f} ({p(row['planted flaw']['p'])}), "
          f"framing {row['revision framing']['mean']:+.2f} ({p(row['revision framing']['p'])})")
OUT["probe"] = {}
for r in read_csv("exp_contamination_probe_scored.csv"):
    if r["doi"] in CORPUS:
        OUT["probe"].setdefault(r["model"], [0, 0])
        OUT["probe"][r["model"]][1] += 1
        OUT["probe"][r["model"]][0] += r["true_positive"] == "True"
print("  abstract probe, title identified: " + ", ".join(f"{NAME[m]} {a}/{b}" for m, (a, b) in OUT["probe"].items()))

# ---- human comparator: tests across articles, equal numbers of points, precision, eLife
recs = [r for r in ALL_MAP if r["judge_model"] == JUDGES[0]]
rows, arts, prec, zero, elife_rows = [], [], defaultdict(lambda: [0, 0]), [], []
for rec in recs:
    s, kind = sets_of(rec)
    src = rec["label_to_source"]
    hs = [x for x in s if kind[x] == "human"]
    zero += [(rec["doi"], x) for x in hs if not s[x]]
    hall = set().union(*(s[x] for x in hs))
    for m in LLMS:
        prec[m][0] += len(s[m] & hall)
        prec[m][1] += len(s[m])
    order = defaultdict(list)
    for cid in sorted(rec["items"], key=lambda i: (i.rstrip("0123456789"), int(re.sub(r"^\D+", "", i)))):
        order[src[cid.rstrip("0123456789")]["id"]].append(cid)
    cl = {i: k for k, c in enumerate(rec["clusters"]) for i in c["ids"]}
    hs2 = [x for x in hs if s[x]]
    if len(hs2) < 2:
        continue
    arow = []
    for x in hs2:
        oth = [y for y in hs2 if y != x]
        row = {"other_human": mean(len(s[x] & s[y]) / len(s[x]) for y in oth)}
        for m in LLMS:
            row[m] = len(s[x] & s[m]) / len(s[x])
            row["eq_" + m] = mean(len(s[x] & {cl[i] for i in order[m][:len(order[y])]}) / len(s[x]) for y in oth)
        row["mean_llm"] = mean(row[m] for m in LLMS)
        row["eq_mean_llm"] = mean(row["eq_" + m] for m in LLMS)
        arow.append(row)
        rows.append(row)
        if rec["journal"] != "eLife":
            elife_rows.append(row)
    arts.append({k: mean(r[k] for r in arow) for k in arow[0]})
keys = LLMS + ["mean_llm"] + ["eq_" + m for m in LLMS] + ["eq_mean_llm"]
OUT["human_extra"] = {
    "n_reviewers": len(rows), "n_articles": len(arts), "zero": zero,
    "reviewer": {k: {"share": mean(r[k] for r in rows), "p": wilcoxon_p([r[k] - r["other_human"] for r in rows])} for k in keys},
    "article": {k: {"share": mean(a[k] for a in arts), "p": wilcoxon_p([a[k] - a["other_human"] for a in arts]),
                    "higher": sum(a[k] > a["other_human"] for a in arts)} for k in keys},
    "other_human": {"reviewer": mean(r["other_human"] for r in rows), "article": mean(a["other_human"] for a in arts)},
    "precision": {m: tuple(prec[m]) for m in LLMS},
    "non_elife": {"n": len(elife_rows), "other_human": mean(r["other_human"] for r in elife_rows),
                  "mean_llm": mean(r["mean_llm"] for r in elife_rows),
                  "p": wilcoxon_p([r["mean_llm"] - r["other_human"] for r in elife_rows])},
}
H = OUT["human_extra"]
print(f"\n=== human comparator ({JUDGES[0]}): {H['n_reviewers']} reviewers in {H['n_articles']} articles; "
      f"{len(zero)} human reports with no concern listed")
for k in keys:
    print(f"  {k:40} reviewer {100 * H['reviewer'][k]['share']:.0f}% ({p(H['reviewer'][k]['p'])}), "
          f"article {100 * H['article'][k]['share']:.0f}% vs {100 * H['other_human']['article']:.0f}% "
          f"({p(H['article'][k]['p'])}, higher in {H['article'][k]['higher']}/{H['n_articles']})")
print("  precision: " + ", ".join(f"{NAME[m]} {a}/{b} ({100 * a / b:.0f}%)" for m, (a, b) in H["precision"].items()))
ne = H["non_elife"]
print(f"  without eLife: n = {ne['n']}, another human {100 * ne['other_human']:.0f}%, mean LLM {100 * ne['mean_llm']:.0f}%, {p(ne['p'])}")

ap = argparse.ArgumentParser()
ap.add_argument("--json")
args = ap.parse_args()
if args.json:
    Path(args.json).write_text(json.dumps(OUT, indent=1, default=float))
