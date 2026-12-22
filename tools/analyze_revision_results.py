#!/usr/bin/env python3
"""Summarize completed revision runs without treating folds as independent trials."""
import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("output/revision_runs"))
    parser.add_argument("--output", type=Path, default=Path("output/revision_analysis"))
    cli = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "revision_runtime"))
    from revision_core import completed_runs, write_json
    selected = completed_runs(cli.runs_root)
    if not selected:
        raise SystemExit("No completed formal revision runs; smoke runs are excluded.")
    rows, pairing, protocol_inputs = [], {}, {}
    for path, obj in selected:
        provenance = json.loads((path.parent / "provenance.json").read_text(encoding="utf-8"))
        shared = {name: provenance[name] for name in ("runtime_sha256", "manifest_sha256", "reference_timestamp", "reference_config_sha256", "split_sha256", "mapping_sha256", "kge_sha256", "feature_sha256")}
        dataset = obj["dataset"]
        if dataset in protocol_inputs and shared != protocol_inputs[dataset]:
            raise ValueError("Runs for this fold use different source/config/input protocols: " + dataset)
        protocol_inputs[dataset] = shared
        rollback_paths = list((path.parent / "predictions/diagnostics").glob("*.rollback.summary.json"))
        rollback = json.loads(rollback_paths[0].read_text(encoding="utf-8")) if rollback_paths else None
        for policy, values in obj["policies"].items():
            row = {"dataset": dataset, "seed": obj["seed"], "variant": obj["variant"], "policy": policy,
                   "predictor": values["predictor"], "acc": values["test"]["acc"], "auc": values["test"]["auc"],
                   "aupr": values["test"]["aupr"], "valid_aupr": values["valid"]["aupr"],
                   "anchor": ("self" if obj["selection"]["anchor_prior_is_self"] else "relation") if "anchor_prior_is_self" in obj["selection"] else "",
                   "rollback": rollback["final_is_rollback"] if rollback else "skipped", "result": str(path)}
            rows.append(row)
            pairing[(dataset, obj["seed"], obj["variant"], policy)] = row
    differences = []
    for row in rows:
        if row["policy"] != "deployed" or row["variant"] == "full":
            continue
        full = pairing.get((row["dataset"], row["seed"], "full", "deployed"))
        if full:
            differences.append({"dataset": row["dataset"], "seed": row["seed"], "variant": row["variant"],
                                "full_minus_variant_aupr": full["aupr"] - row["aupr"]})
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["variant"], row["policy"])].append(row)
    summary = []
    def disagreement(values):
        n = len(values)
        return (1 - sum(count * (count - 1) for count in Counter(values).values()) / (n * (n - 1))) if n > 1 else ""
    for (dataset, variant, policy), values in sorted(groups.items()):
        scores = [value["aupr"] for value in values]
        rollbacks = [value["rollback"] for value in values if value["rollback"] != "skipped"]
        summary.append({"dataset": dataset, "variant": variant, "policy": policy, "seeds": len(scores),
                        "mean_aupr": statistics.mean(scores), "seed_sample_sd": statistics.stdev(scores) if len(scores) > 1 else "",
                        "gate_deployment_rate": sum(value["predictor"] == "gate" for value in values) / len(values),
                        "gate_decision_disagreement": disagreement([value["predictor"] == "gate" for value in values]),
                        "predictor_disagreement": disagreement([value["predictor"] for value in values]),
                        "rollback_rate": sum(rollbacks) / len(rollbacks) if rollbacks else "",
                        "rollback_disagreement": disagreement(rollbacks),
                        "anchor_disagreement": disagreement([value["anchor"] for value in values if value["anchor"]])})
    policy_differences = []
    for row in rows:
        if row["variant"] == "full" and row["policy"] != "deployed":
            full = pairing[(row["dataset"], row["seed"], "full", "deployed")]
            policy_differences.append({"dataset": row["dataset"], "seed": row["seed"], "policy": row["policy"],
                                       "full_minus_policy_aupr": full["aupr"] - row["aupr"]})
    cli.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("per_seed.csv", rows), ("paired_differences.csv", differences),
                       ("within_full_policy_differences.csv", policy_differences), ("per_fold_seed_summary.csv", summary)):
        with (cli.output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            if data:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    write_json(cli.output / "analysis_scope.json", {"completed_formal_runs": len(selected),
        "scope": "Within each fixed fold, mean and sample SD over independent training seeds. No fold-level independence or p-value claim."})
    print("Summarized {} completed runs into {}".format(len(selected), cli.output.resolve()))


if __name__ == "__main__":
    main()
