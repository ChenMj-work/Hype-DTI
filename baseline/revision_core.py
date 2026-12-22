"""Pure Python selection, metrics, alignment and reproducible sampling helpers."""
import csv
import hashlib
import json
import math
import random
from pathlib import Path

SPLIT_FILES = ("train.tsv", "train_neg.tsv", "valid.tsv", "valid_neg.tsv", "test.tsv", "test_neg.tsv")
VARIANTS = ("full", "no_forward_filter", "no_reverse", "no_outer_rollback")
PROTOCOL = "hype_revision_v1_1"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(seed, stage):
    text = "{}:{}".format(seed, stage).encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:4], "big")


def stage_seed(seed, stage):
    # DGL's C++ packed function accepts a signed 32-bit int, unlike NumPy's
    # unsigned range. Keep every library on the same portable seed.
    return stable_seed(seed, stage) & 0x7FFFFFFF


def sample_cartesian(drugs, targets, relation, ratio, seed, stage, cap=None):
    drugs, targets = tuple(sorted(drugs)), tuple(sorted(targets))
    size = len(drugs) * len(targets)
    if not 0 <= ratio <= 1 or not size:
        raise ValueError("Invalid Cartesian ratio or empty features")
    count = int(size * ratio)
    if cap is not None:
        count = min(count, cap)
    rng = random.Random(stable_seed(seed, "candidate:" + stage))
    return [(drugs[index // len(targets)], relation, targets[index % len(targets)])
            for index in rng.sample(range(size), count)]


def unfiltered_forward(predictions, pos_count, neg_count, seed):
    if min(pos_count, neg_count) < 0 or pos_count + neg_count > len(predictions):
        raise ValueError("Insufficient candidates for matched forward quotas")
    positive = list(predictions[:pos_count])
    positive_ids = {triple for triple, _ in positive}
    lower_half = [(triple, score) for triple, score in predictions[len(predictions) // 2:]
                  if triple not in positive_ids]
    rng = random.Random(stable_seed(seed, "forward_unfiltered"))
    return positive, rng.sample(lower_half, neg_count)


class BestState:
    """Select a state strictly by validation score, with earliest-epoch ties."""
    def __init__(self):
        self.score, self.epoch, self.state, self.metrics = float("-inf"), None, None, None

    def consider(self, score, epoch, snapshot, metrics):
        if not all(math.isfinite(float(value)) for value in metrics):
            raise ValueError("Nonfinite validation metric")
        if score > self.score:
            self.score, self.epoch = float(score), epoch
            self.state, self.metrics = snapshot(), tuple(metrics)
            return True
        return False


def assert_metric_tuple(actual, expected, tolerance=1e-7):
    if len(actual) != len(expected) or any(not math.isfinite(float(x)) for x in actual):
        raise AssertionError("Invalid recomputed metrics")
    if any(abs(float(a) - float(b)) > tolerance for a, b in zip(actual, expected)):
        raise AssertionError("Restored state metrics differ: {} vs {}".format(actual, expected))


def metrics(labels, probabilities, predictions=None):
    labels, probabilities = list(labels), list(probabilities)
    if not labels or len(labels) != len(probabilities) or set(labels) != {0, 1}:
        raise ValueError("Metrics require aligned binary labels containing both classes")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities):
        raise ValueError("Probabilities must be finite values in [0,1]")
    if predictions is None:
        predictions = [int(p > 0.5) for p in probabilities]
    if len(predictions) != len(labels) or any(p not in (0, 1) for p in predictions):
        raise ValueError("Invalid prediction classes")
    groups = {}
    for y, p in zip(labels, probabilities):
        group = groups.setdefault(p, [0, 0])
        group[y] += 1
    positives = sum(labels)
    negatives = len(labels) - positives
    seen_pos, seen_total, average_precision = 0, 0, 0.0
    for probability in sorted(groups, reverse=True):
        nneg, npos = groups[probability]
        seen_pos += npos
        seen_total += npos + nneg
        average_precision += npos / positives * (seen_pos / seen_total)
    seen_negative, wins = 0, 0.0
    for probability in sorted(groups):
        nneg, npos = groups[probability]
        wins += npos * (seen_negative + 0.5 * nneg)
        seen_negative += nneg
    fp = sum(y == 0 and p == 1 for y, p in zip(labels, predictions))
    return {"acc": sum(y == p for y, p in zip(labels, predictions)) / len(labels),
            "auc": wins / (positives * negatives), "aupr": average_precision, "fp": fp,
            "n": len(labels)}


def rollback_accept(before, after, config):
    tolerance = float(config["rollback_min_delta"])
    if config["rollback_adaptive_min_delta"]:
        p = min(max(before["aupr"], 1e-6), 1 - 1e-6)
        tolerance = max(tolerance, config["rollback_valid_se_scale"] * math.sqrt(p * (1 - p) / before["n"]))
    keep = after["aupr"] >= before["aupr"] + tolerance
    if config["relation_robust_rollback"]:
        keep = keep and after["auc"] >= before["auc"] - config["rollback_auc_tolerance"]
        keep = keep and after["acc"] >= before["acc"] - config["rollback_acc_tolerance"]
        if config["rollback_require_valid_fp_not_worse"]:
            keep = keep and after["fp"] <= before["fp"] + config["rollback_fp_tolerance"]
    return bool(keep)


def stratified_indices(labels, rng, sample_size=None):
    if set(labels) != {0, 1}:
        raise ValueError("Both classes are required for stratified bootstrap")
    positive = [index for index, y in enumerate(labels) if y == 1]
    negative = [index for index, y in enumerate(labels) if y == 0]
    if sample_size is None:
        npos, nneg = len(positive), len(negative)
    else:
        if sample_size < 2 or sample_size % 2:
            raise ValueError("Sample size must be an even integer >= 2")
        npos = nneg = sample_size // 2
    return [rng.choice(positive) for _ in range(npos)] + [rng.choice(negative) for _ in range(nneg)]


def read_predictions(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty predictions: " + str(path))
    keys = ("head", "relation", "tail") if all(k in rows[0] for k in ("head", "relation", "tail")) else ("head_id", "relation_id", "tail_id")
    index = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in index:
            raise ValueError("Duplicate pair identity: " + str(key))
        row["label"] = int(row["label"])
        for column in ("prob_pos", "prob_gate", "prob_self", "prob_relation", "prob_equal_logit"):
            if column in row:
                row[column] = float(row[column])
        for column in ("pred_gate", "pred_self", "pred_relation", "pred_equal_logit"):
            if column in row:
                row[column] = int(row[column])
        index[key] = row
    return index


def align_predictions(left, right):
    if set(left) != set(right):
        raise ValueError("Prediction identities differ between models")
    keys = sorted(left)
    if any(left[key]["label"] != right[key]["label"] for key in keys):
        raise ValueError("Labels differ between models")
    return [left[key] for key in keys], [right[key] for key in keys]


def assert_disjoint(valid, test):
    # Relation ids can differ for the same drug-target pair.
    pairs = lambda table: {(key[0], key[-1]) for key in table}
    if pairs(valid) & pairs(test):
        raise ValueError("Validation and test share pair identities")


def completed_runs(runs_root, datasets=None):
    """One completed attempt per job, with matching completion fingerprints."""
    selected = {}
    for path in sorted(Path(runs_root).rglob("result.json")):
        marker_path = path.parent / "completed.json"
        if not marker_path.is_file():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        if obj["protocol"] != PROTOCOL or (datasets and obj["dataset"] not in datasets):
            continue
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("fingerprint") != obj["fingerprint"]:
            raise ValueError("Completion/result fingerprint mismatch: " + str(path))
        key = (obj["dataset"], obj["seed"], obj["variant"])
        if key in selected:
            previous = selected[key][1]
            if previous["fingerprint"] != obj["fingerprint"]:
                raise ValueError("Multiple configurations for the same job; select separate run directories: " + str(key))
            if any(previous[field] != obj[field] for field in ("selection", "policies")):
                raise ValueError("Repeated job produced different results; select an explicit attempt: " + str(key))
        selected[key] = (path, obj)
    return list(selected.values())
