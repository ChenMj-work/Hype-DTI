#!/usr/bin/env python3
"""Conditional validation bootstrap of exact Our runs or new fixed gate candidates.

This never retrains a model, reselects an epoch, or claims an end-to-end counterfactual.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--source", choices=("archived-rollback", "new-gate"), default="archived-rollback")
    parser.add_argument("--runs-root", type=Path, default=Path("output/revision_runs"))
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--output", type=Path, default=Path("output/revision_validation_replay"))
    cli = parser.parse_args()
    if cli.replicates < 1:
        parser.error("--replicates must be positive")
    root = cli.project_root.resolve()
    sys.path.insert(0, str(root / "revision_runtime"))
    from revision_core import (completed_runs, align_predictions, assert_disjoint, metrics, read_predictions,
                               rollback_accept, stable_seed, stratified_indices, write_json)
    from revision_rules import authorize_gate
    defaults = json.loads((root / "revision_runtime/server_defaults.json").read_text(encoding="utf-8"))
    rng = random.Random(cli.seed)
    manifest = json.loads((root / "configs/revision/full_runs.json").read_text(encoding="utf-8"))
    runs = [row for row in manifest["runs"] if not cli.datasets or row["dataset"] in cli.datasets]
    if cli.datasets and {row["dataset"] for row in runs} != set(cli.datasets):
        raise ValueError("Unknown requested dataset")
    events, summaries, skipped = [], [], []

    def score(rows, column, indices=None, class_column=None, rollback=False):
        selected = rows if indices is None else [rows[index] for index in indices]
        probabilities = [row[column] for row in selected]
        predictions = ([row[class_column] for row in selected] if class_column else
                       [int(p >= 0.5) for p in probabilities] if rollback else None)
        return metrics([row["label"] for row in selected], probabilities, predictions)

    if cli.source == "archived-rollback":
        for run in runs:
            config = dict(defaults)
            config.update(json.loads((root / run["config_relative"]).read_text(encoding="utf-8")))
            if not config["relation_valid_rollback"]:
                raise ValueError("Authoritative Full config does not enable outer rollback")
            directory = root / "var_pkls" / run["dataset"] / "diagnostics"
            before_path = directory / (run["timestamp"] + "__train_relation_before__valid.csv")
            after_path = directory / (run["timestamp"] + "__train_relation_after__valid.csv")
            before_table, after_table = read_predictions(before_path), read_predictions(after_path)
            before, after = align_predictions(before_table, after_table)
            test_before = read_predictions(directory / (run["timestamp"] + "__train_relation_before__test.csv"))
            test_after = read_predictions(directory / (run["timestamp"] + "__train_relation_after__test.csv"))
            assert_disjoint(before_table, test_before)
            left_test, right_test = align_predictions(test_before, test_after)
            test_metrics = {False: score(left_test, "prob_pos", rollback=True), True: score(right_test, "prob_pos", rollback=True)}
            base_keep = rollback_accept(score(before, "prob_pos", rollback=True), score(after, "prob_pos", rollback=True), config)
            summary_path = directory / (run["timestamp"] + "__train_relation.rollback.summary.json")
            recorded = json.loads(summary_path.read_text(encoding="utf-8"))
            if base_keep != (not recorded["final_is_rollback"]):
                raise ValueError("Replayed original decision differs from the archived summary: " + run["dataset"])
            labels = [row["label"] for row in before]
            # Per-run RNG avoids changing one fold's draws when another fold is omitted.
            rng = random.Random(stable_seed(cli.seed, run["dataset"] + ":archived-rollback"))
            accepted, flipped = 0, 0
            for index in range(cli.replicates):
                draws = stratified_indices(labels, rng)
                left, right = score(before, "prob_pos", draws, rollback=True), score(after, "prob_pos", draws, rollback=True)
                keep = rollback_accept(left, right, config)
                accepted += keep
                flipped += keep != base_keep
                events.append({"dataset": run["dataset"], "replicate": index, "decision": "keep" if keep else "rollback",
                               "flipped": keep != base_keep, "valid_delta_aupr": right["aupr"] - left["aupr"],
                               "fixed_candidate_test_aupr": test_metrics[keep]["aupr"]})
            summaries.append({"dataset": run["dataset"], "source_timestamp": run["timestamp"], "original_keep": base_keep,
                              "replicates": cli.replicates, "keep_rate": accepted / cli.replicates,
                              "flip_rate": flipped / cli.replicates,
                              "before_test_aupr": test_metrics[False]["aupr"], "after_test_aupr": test_metrics[True]["aupr"]})
    else:
        for path, result in completed_runs(cli.runs_root, cli.datasets):
            configs = list((path.parent / "predictions/diagnostics").glob("*run_config.json"))
            if len(configs) != 1:
                raise ValueError("Expected one resolved config in " + str(path.parent))
            config = dict(defaults)
            config.update(json.loads(configs[0].read_text(encoding="utf-8")))
            args = SimpleNamespace(**config)
            valid_table, test_table = read_predictions(path.parent / "gate_valid.csv"), read_predictions(path.parent / "gate_test.csv")
            assert_disjoint(valid_table, test_table)
            valid = list(valid_table.values())
            test = list(test_table.values())
            fixed_test = {key: score(test, "prob_" + key, class_column="pred_" + key) for key in ("gate", "self", "relation")}
            labels = [row["label"] for row in valid]

            def policy(indices=None):
                values = {key: score(valid, "prob_" + key, indices, "pred_" + key) for key in fixed_test}
                expert_values = {key: tuple(values[key][name] for name in ("acc", "auc", "aupr")) for key in ("self", "relation")}
                gate_values = tuple(values["gate"][name] for name in ("acc", "auc", "aupr"))
                return authorize_gate(gate_values, expert_values, args, len(valid))["predictor"]
            base = policy()
            if base != result["selection"]["predictor"]:
                raise ValueError("Original gate authorization cannot be reproduced")
            rng = random.Random(stable_seed(cli.seed, result["fingerprint"] + ":new-gate"))
            counts, flipped = {key: 0 for key in fixed_test}, 0
            for index in range(cli.replicates):
                predictor = policy(stratified_indices(labels, rng))
                counts[predictor] += 1
                flipped += predictor != base
                events.append({"dataset": result["dataset"], "training_seed": result["seed"], "variant": result["variant"],
                               "replicate": index, "decision": predictor, "flipped": predictor != base,
                               "fixed_candidate_test_aupr": fixed_test[predictor]["aupr"], "result": str(path)})
            summaries.append({"dataset": result["dataset"], "training_seed": result["seed"], "variant": result["variant"],
                              "replicates": cli.replicates, "original_predictor": base,
                              "gate_rate": counts["gate"] / cli.replicates, "self_rate": counts["self"] / cli.replicates,
                              "relation_rate": counts["relation"] / cli.replicates, "flip_rate": flipped / cli.replicates,
                              "result": str(path)})
    if not summaries:
        raise SystemExit("No eligible complete runs found")
    cli.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("bootstrap_events.csv", events), ("decision_stability.csv", summaries)):
        with (cli.output / filename).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(cli.output / "scope.json", {"source": cli.source, "replicates": cli.replicates,
        "scope": "Conditional replay of fixed candidates. Does not rerun early stopping, inner distillation, anchor selection during training or downstream gate branches. No end-to-end robustness or generalization CI claim."})
    print("Replayed {} fixed-candidate decisions; output={}".format(len(summaries), cli.output.resolve()))


if __name__ == "__main__":
    main()
