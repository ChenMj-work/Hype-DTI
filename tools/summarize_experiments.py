"""Report AP comparisons from complete training runs. All scores are percentages."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

FAMILIES = ("ago", "blocker", "e-")
FOLDS = range(5)
SEEDS = range(5)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def one(folder, file="result.json"):
    matches = [p for p in folder.glob("*/" + file) if (p.parent / "completed.json").is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one complete attempt under {folder}, found {len(matches)}")
    path = matches[0]
    marker = read(path.parent / "completed.json")
    if marker.get("success") is False:
        raise ValueError("Failed job: " + str(path))
    return path, marker, read(path)


def check(row, dataset, seed):
    if row["dataset"] != dataset or row["seed"] != seed:
        raise ValueError(f"Wrong dataset or seed for {dataset}, seed {seed}")


def compare(left, right):
    if len(left) != 5 or len(right) != 5 or any(not 0 <= x <= 1 for x in left + right):
        raise ValueError("Expected five pairs of scores in [0,1]")
    differences = [100 * (x - y) for x, y in zip(left, right)]
    return dict(left_mean=100 * mean(left), left_sample_sd=100 * stdev(left),
                right_mean=100 * mean(right), right_sample_sd=100 * stdev(right),
                paired_differences_pp=differences, mean_difference_pp=mean(differences),
                left_higher=sum(d > 0 for d in differences))


def revision(root, ds, seed, variant):
    path, marker, row = one(root / "revision_runs" / ds / f"seed_{seed}" / variant)
    check(row, ds, seed)
    if (row["protocol"] != "hype_revision_v1_1" or row["variant"] != variant
            or marker["fingerprint"] != row["fingerprint"]):
        raise ValueError("Wrong HYPE-DTI protocol or fingerprint: " + str(path))
    return row


def table2b(root, family):
    """Table 2B and S9D. Compare two outputs on the same 15 Full/A6 pairs."""
    policies = ("self", "deployed")
    pairs = {policy: [] for policy in policies}
    for seed in range(3):
        for fold in FOLDS:
            ds = f"{family}_10shots_{fold}"
            models = [revision(root, ds, seed, v) for v in ("full", "no_forward_filter")]
            for policy in policies:
                values = [m["policies"][policy]["test"]["aupr"] for m in models]
                if any(not 0 <= x <= 1 for x in values):
                    raise ValueError(f"Invalid AP for {ds}, seed {seed}, {policy}")
                pairs[policy].append(values)
    result = {}
    for policy, scores in pairs.items():
        delta = [100 * (a - b) for a, b in scores]
        result[policy] = dict(pairs=len(scores), full_AP_pct=100 * mean(a for a, _ in scores),
                              A6_AP_pct=100 * mean(b for _, b in scores),
                              full_minus_A6_pp=mean(delta), full_higher=sum(d > 0 for d in delta),
                              A6_higher=sum(d < 0 for d in delta), equal=sum(d == 0 for d in delta))
    return result


def figure2(root, family):
    left, right = [], []
    for seed in SEEDS:
        a, b = [], []
        for fold in FOLDS:
            ds = f"{family}_10shots_{fold}"
            key = Path(ds) / f"seed_{seed}"
            h = revision(root, ds, seed, "full")
            path, marker, m = one(root / "mosedti" / key)
            check(m, ds, seed)
            if marker["result_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("MoseDTI result digest mismatch: " + str(path))
            a.append(h["policies"]["deployed"]["test"]["aupr"])
            b.append(m["ap"])
        left.append(mean(a))
        right.append(mean(b))
    return compare(left, right)


def table3(root, family):
    left, right = [], []
    for fold in FOLDS:
        ds = f"{family}_10shots_{fold}"
        folder = root / "paired_joint15_20261130" / ds / "seed_0" / "full"
        path, _, pair = one(folder, "paired_result.json")
        for x in ("identical_gate_init", "identical_complete_initial_state",
                  "identical_training_dataset", "frozen_esm_kg_identical"):
            if not pair[x]:
                raise ValueError("Unmatched pair: " + str(path))
        for arm, values in (("frozen", left), ("joint", right)):
            row = pair[arm]
            check(row, ds, 0)
            if row["primary_record"] != "corrected_evaluation" or row["joint"] != (arm == "joint"):
                raise ValueError("Wrong evaluation arm: " + str(path))
            values.append(row["corrected_evaluation"]["deployment_test"]["aupr"])
    return compare(left, right)


def table4(root):
    left, right = [], []
    for fold in FOLDS:
        ds = f"bio_cluster_20261204_ago_p{fold}"
        hashes = set()
        for method, name, values in (("full", "historical_deployment_on_final_state", left),
                                     ("mosedti", "deployed", right)):
            path, marker, row = one(root / "cluster" / ds / method)
            check(row, ds, 0)
            check(marker, ds, 0)
            if marker["method"] != method:
                raise ValueError("Wrong method: " + str(path))
            hashes.add(marker["split_sha256"])
            values.append(row["final_state_test"][name])
        if len(hashes) != 1:
            raise ValueError("Different cluster partitions: " + ds)
    return {key: compare([x[key] for x in left], [x[key] for x in right])
            for key in ("aupr", "auc", "acc")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["figure2", "table2b", "table3", "table4"])
    parser.add_argument("--root", type=Path, default=Path("output"))
    args = parser.parse_args()
    if args.experiment == "table4":
        scores = table4(args.root)
    else:
        fn = {"figure2": figure2, "table2b": table2b, "table3": table3}[args.experiment]
        scores = {family: fn(args.root, family) for family in FAMILIES}
    print(json.dumps(dict(experiment=args.experiment, scores=scores), indent=2))


if __name__ == "__main__":
    main()
