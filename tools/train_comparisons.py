"""Train the matched Fig. 2 comparator or the two Table 4 arms on GPU 0."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATASETS = [f"{family}_10shots_{i}" for family in ("ago", "blocker", "e-") for i in range(5)]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def inputs(resources, features, allow_rebuilt):
    import torch
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    inputs, esm, rebuilt = {}, {}, []
    for rel, expected in {**resources["shared"], **resources["external"]}.items():
        cache = rel.startswith("var_features/")
        if cache and not features:
            continue
        inputs[rel] = sha(ROOT / rel)
        if inputs[rel] != expected:
            if cache and allow_rebuilt:
                rebuilt.append(rel)
            else:
                raise ValueError("File hash mismatch: " + rel)
    for name, expected in resources["esm"].items():
        esm[name] = sha(hub / name)
        if esm[name] != expected:
            raise ValueError("ESM-1b hash mismatch: " + name)
    if rebuilt:
        print("Using locally rebuilt features with different file hashes:", rebuilt, flush=True)
    return dict(success=True, inputs_sha256=inputs, esm_files_sha256=esm,
                rebuilt_feature_files=rebuilt)


def cluster_hash(dataset, resources):
    manifest = load(EXP / "split_manifests" / (dataset + ".json"))
    stored = manifest.pop("sha256")
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if (manifest["dataset"] != dataset or stored != hashlib.sha256(raw).hexdigest()
            or stored != resources["cluster_manifests"][int(dataset[-1])]):
        raise ValueError("Cluster manifest mismatch: " + dataset)
    return stored


def run(job, env, preflight, resources):
    dataset, seed, method = job
    matched = method == "matched"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = (ROOT / "output" / "mosedti" / dataset / f"seed_{seed}" if matched
            else ROOT / "output" / "cluster" / dataset / method)
    attempt = path / stamp
    attempt.mkdir(parents=True, exist_ok=False)
    env = dict(env, PYTHONHASHSEED=str(seed))
    if matched:
        for name in ("var_models", "var_pkls"):
            (ROOT / name / dataset).mkdir(parents=True, exist_ok=True)
        env["RUN_OUT"] = str(attempt)
        args = ["-m", "baseline.matched", "--dataset", dataset, "--device_num", "0", "--seed", str(seed)]
    else:
        preflight = dict(preflight, split_sha256=cluster_hash(dataset, resources))
        args = [str(EXP / "run_budget.py"), "--root", str(ROOT), "--dataset", dataset,
                "--method", method, "--attempt", str(attempt)]
    write(attempt / "preflight.json", preflight)
    print("Starting", job, attempt, flush=True)
    subprocess.run([sys.executable, "-u"] + args, cwd=str(ROOT), env=env, check=True)
    if matched:
        result = load(attempt / "result.json")
        if (result["dataset"] != dataset or result["seed"] != seed
                or not 0 <= result["reload_max_error"] <= 1e-6
                or result["test_sha256"] != sha(attempt / "test.csv")
                or result["checkpoint_sha256"] != sha(attempt / "selected.pt")):
            raise ValueError("MoseDTI output verification failed: " + str(attempt))
        write(attempt / "completed.json", dict(success=True, dataset=dataset, seed=seed,
                                               result_sha256=sha(attempt / "result.json")))
    elif not load(attempt / "completed.json")["success"]:
        raise ValueError("Incomplete cluster run: " + str(attempt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="comparison", required=True)
    fig = commands.add_parser("mosedti", help="Fig. 2, matched MoseDTI")
    fig.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    fig.add_argument("--seeds", type=int, nargs="+", choices=range(5), default=list(range(5)))
    cluster = commands.add_parser("cluster", help="Table 4, AGO cluster partitions")
    cluster.add_argument("--partitions", type=int, nargs="+", choices=range(5), default=list(range(5)))
    cluster.add_argument("--methods", nargs="+", choices=("full", "mosedti"), default=["full", "mosedti"])
    cluster.add_argument("--allow-rebuilt-features", action="store_true",
                         help="Record differing feature-file hashes when using locally rebuilt caches")
    for command in (fig, cluster):
        command.add_argument("--execute", action="store_true", help="Run the jobs instead of listing them")
    cli = parser.parse_args()
    is_cluster = cli.comparison == "cluster"
    if is_cluster:
        jobs = [(f"bio_cluster_20261204_ago_p{i}", 0, m) for i in cli.partitions for m in cli.methods]
    else:
        jobs = [(ds, s, "matched") for ds in cli.datasets for s in cli.seeds]
    if len(set(jobs)) != len(jobs):
        parser.error("Each job must occur once")
    print("Jobs:", len(jobs), flush=True)
    if not cli.execute:
        for dataset, seed, method in jobs:
            print(dataset, "seed", seed, method)
        return
    if sys.flags.optimize or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Enable Python assertions for the experiment checks")
    if "0" not in [x.strip() for x in os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")]:
        parser.error("These comparisons require access to GPU 0")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", DGLBACKEND="pytorch")
    resources = load(EXP / "configs/resources.json")
    preflight = inputs(resources, is_cluster and "full" in cli.methods,
                       getattr(cli, "allow_rebuilt_features", False))
    if is_cluster:
        subprocess.run([sys.executable, str(EXP / "prepare_clusters.py")], cwd=str(ROOT), env=env, check=True)
    for job in jobs:
        run(job, env, preflight, resources)


if __name__ == "__main__":
    main()
