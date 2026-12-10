"""Classify new documents with the trained system (results/system.joblib).

  python classify.py "The striker scored twice as the league leaders won 3-1"
  python classify.py --file docs.txt             # one document per line
  cat article.txt | python classify.py --stdin --whole
  python classify.py --no-abstain "..."          # always answer, ignore thresholds
  python classify.py --json "..."                # machine-readable output

For every document the output gives: topic (or "uncertain"), confidence, detected text
type, the next-best topics, and the words that drove the decision.
"""
import argparse
import json
import sys

import joblib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="*")
    ap.add_argument("--file"), ap.add_argument("--stdin", action="store_true")
    ap.add_argument("--whole", action="store_true", help="treat the file/stdin as ONE document")
    ap.add_argument("--model", default="results/system.joblib")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--evidence", type=int, default=5)
    ap.add_argument("--no-abstain", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    clf = joblib.load(a.model)
    docs = list(a.texts)
    for src in ([open(a.file, encoding="utf-8")] if a.file else []) + ([sys.stdin] if a.stdin else []):
        raw = src.read()
        docs += [raw] if a.whole else [l for l in raw.splitlines() if l.strip()]
    if not docs:
        ap.error("give text arguments, --file or --stdin")

    results = []
    for doc in docs:
        r = clf.classify(doc, top_k=a.top, n_evidence=a.evidence)
        if a.no_abstain:
            r["topic"], r["abstained"] = r["best_guess"], False
        results.append(r)
        if a.json:
            continue
        label = r["topic"] if r["topic"] else f"UNCERTAIN (best guess: {r['best_guess']})"
        print(f"> {doc[:90].strip()}{'...' if len(doc) > 90 else ''}")
        print(f"  topic: {label}   confidence {r['confidence']:.2f}"
              + (f" (needs >= {r['threshold']:.2f} for this text type)" if r["abstained"] else ""))
        if r["register"]:
            print(f"  text type: {r['register']}")
        print("  alternatives: " + ", ".join(f"{c} {p:.2f}" for c, p in r["alternatives"]))
        if r["evidence"]:
            print("  because of: " + ", ".join(f"{w} ({s:.2f})" for w, s in r["evidence"]))
    if a.json:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
