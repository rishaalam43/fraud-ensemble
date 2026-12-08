"""fraudscore - score transactions with a saved ensemblefraud model.

Loads model.json, computes a risk score (the forest's mean fraud probability)
for every row of a CSV, flags rows whose score is at or above the model's
threshold, and writes the input columns plus risk_score, flag and up to three
reason codes per flagged row.

Reason codes are occlusion-style explanations: each feature in turn is
replaced with its training median and the forest is re-scored. The features
whose replacement lowers the score the most are the reasons, reported as
"feature (-drop)". Features whose replacement does not lower the score are
never listed. Blank feature cells are filled with the training median.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .ensemblefraud import FORMAT, predict_proba

TOP_REASONS = 3


def load_model(path: str) -> Dict:
    """Read and sanity-check a model.json written by ensemblefraud."""
    with open(path, encoding="utf-8") as fh:
        try:
            model = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} is not valid JSON: {exc}") from None
    if not isinstance(model, dict) or model.get("format") != FORMAT:
        raise ValueError(f"{path} is not an ensemblefraud model ({FORMAT})")
    for key in ("features", "trees", "threshold", "medians"):
        if key not in model:
            raise ValueError(f"{path} is missing '{key}'")
    return model


def to_vector(model: Dict, record: Dict[str, str]) -> List[float]:
    """Model-ordered feature vector from a CSV record; blanks become the median."""
    vector = []
    for name in model["features"]:
        cell = (record.get(name) or "").strip()
        if not cell:
            vector.append(float(model["medians"][name]))
            continue
        try:
            vector.append(float(cell))
        except ValueError:
            raise ValueError(f"feature '{name}' has non-numeric value {cell!r}") from None
    return vector


def reason_codes(model: Dict, row: Sequence[float], top: int = TOP_REASONS,
                 base: Optional[float] = None) -> List[Tuple[str, float]]:
    """Features whose replacement by the training median lowers the score most."""
    trees = model["trees"]
    if base is None:
        base = predict_proba(trees, [row])[0]
    drops = []
    for j, name in enumerate(model["features"]):
        probe = list(row)
        probe[j] = float(model["medians"][name])
        drop = base - predict_proba(trees, [probe])[0]
        if drop > 1e-9:
            drops.append((name, drop))
    drops.sort(key=lambda kv: -kv[1])
    return drops[:top]


def score_rows(model: Dict, X: Sequence[Sequence[float]],
               threshold: Optional[float] = None) -> List[Dict]:
    """Score, flag and explain each row. Returns one result dict per row."""
    cut = model["threshold"] if threshold is None else threshold
    results = []
    for row, score in zip(X, predict_proba(model["trees"], X)):
        flagged = score >= cut
        reasons = reason_codes(model, row, base=score) if flagged else []
        results.append({"risk_score": score, "flag": int(flagged), "reasons": reasons})
    return results


def summarize(results: Sequence[Dict], threshold: float) -> Dict:
    """Counts, flag rate and how often each feature is the leading reason."""
    flagged = [r for r in results if r["flag"]]
    leading = Counter(r["reasons"][0][0] for r in flagged if r["reasons"])
    return {"rows_scored": len(results), "rows_flagged": len(flagged),
            "flag_rate": len(flagged) / len(results) if results else 0.0,
            "threshold": threshold, "leading_reasons": dict(leading.most_common())}


def score_file(model: Dict, in_path: str, out_path: str,
               threshold: Optional[float] = None) -> Tuple[Dict, List[Dict]]:
    """Score a CSV and write the annotated copy. Returns (summary, flagged rows)."""
    with open(in_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        missing = [f for f in model["features"] if f not in fields]
        if missing:
            raise ValueError(f"columns required by the model are missing: {missing}")
        records = list(reader)
    if not records:
        raise ValueError(f"{in_path} has no rows")
    X = []
    for line, record in enumerate(records, start=2):
        try:
            X.append(to_vector(model, record))
        except ValueError as exc:
            raise ValueError(f"{in_path} line {line}: {exc}") from None
    cut = model["threshold"] if threshold is None else threshold
    results = score_rows(model, X, cut)
    extra = ["risk_score", "flag"] + [f"reason_{k + 1}" for k in range(TOP_REASONS)]
    flagged_rows = []
    id_field = fields[0] if fields[0] not in model["features"] else None
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields + extra)
        writer.writeheader()
        for line, (record, result) in enumerate(zip(records, results), start=2):
            out = dict(record)
            out["risk_score"] = f"{result['risk_score']:.4f}"
            out["flag"] = result["flag"]
            for k in range(TOP_REASONS):
                if k < len(result["reasons"]):
                    name, drop = result["reasons"][k]
                    out[f"reason_{k + 1}"] = f"{name} (-{drop:.3f})"
                else:
                    out[f"reason_{k + 1}"] = ""
            writer.writerow(out)
            if result["flag"]:
                row_id = record[id_field] if id_field else f"line {line}"
                flagged_rows.append({"line": line, "id": row_id,
                                     "risk_score": result["risk_score"],
                                     "reasons": [n for n, _ in result["reasons"]]})
    return summarize(results, cut), flagged_rows


def render(summary: Dict, flagged: List[Dict], out_path: str, show: int = 10) -> str:
    lines = [f"rows scored:  {summary['rows_scored']}",
             f"rows flagged: {summary['rows_flagged']}",
             f"flag rate:    {summary['flag_rate']:.1%} (threshold {summary['threshold']:.4f})"]
    if flagged:
        lines += ["", "leading reason among flagged rows:"]
        for name, count in summary["leading_reasons"].items():
            lines.append(f"  {name:<24} {count}")
        top = sorted(flagged, key=lambda r: -r["risk_score"])[:show]
        lines += ["", f"highest-risk rows (up to {show}):"]
        for r in top:
            lines.append(f"  {r['id']:<10} {r['risk_score']:.3f}  {', '.join(r['reasons'])}")
    lines += ["", f"scored file written to {out_path}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fraudscore", description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="model.json written by ensemblefraud")
    p.add_argument("--data", required=True, help="CSV of transactions to score")
    p.add_argument("--out", default="scored.csv", help="annotated output CSV")
    p.add_argument("--threshold", type=float, help="override the model's threshold")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.add_argument("--fail-on-flagged", action="store_true",
                   help="exit with status 1 when any row is flagged")
    args = p.parse_args(argv)
    try:
        model = load_model(args.model)
        summary, flagged = score_file(model, args.data, args.out, args.threshold)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({**summary, "flagged": flagged}, indent=2))
    else:
        print(render(summary, flagged, args.out))
    return 1 if args.fail_on_flagged and summary["rows_flagged"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
