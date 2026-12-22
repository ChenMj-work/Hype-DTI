"""Rerun the historical Full protocol, enhanced MoseDTI, true-label Self and an isolated joint pilot."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import types
from pathlib import Path

from source_patch import patch_source

HERE = Path(__file__).resolve().parent
DATASETS = ["{}_10shots_{}".format(family, fold) for family in ("ago", "blocker", "e-") for fold in range(5)]
VARIANTS = ("full", "b1", "b2")
PROTOCOL = "historical_full_paired_joint15_20261130"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def numeric_evidence_hash():
    evidence = HERE / "configs/historical_numeric_evidence.json"
    return sha256(evidence) if evidence.is_file() else None


def source_hashes():
    return {str(p.relative_to(HERE)).replace("\\", "/"): sha256(p)
            for p in sorted(HERE.rglob("*.py")) if "__pycache__" not in p.parts}


def load_pipeline():
    sys.path.insert(0, str(HERE / "source_basis"))
    import esm_model
    from gate_stage import install_joint_gate
    install_joint_gate(esm_model.GateModel)
    # Original utils relies on pickle through wildcard imports. Inject the
    # missing standard-library name without modifying any scientific function.
    import pickle
    import utils_mine
    utils_mine.pickle = pickle
    import historical_support as support
    from historical_export import export_final
    from gate_stage import make_gate, run_gate_stage
    source, edits = patch_source((HERE / "source_basis/std_main.py").read_text(encoding="utf-8"))
    module = types.ModuleType("historical_full_pipeline")
    module.__file__ = str(HERE / "source_basis/std_main.py")
    for name in ("stage_started", "epoch_record", "stage_finished", "resolve_model", "capture_gate_valid_event", "capture_test_event"):
        module.__dict__[name] = getattr(support, name)
    module.__dict__.update(export_final=export_final, make_gate=make_gate, run_gate_stage=run_gate_stage)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module, edits, source


def inputs_for(root, config):
    paths = [root / "var_data" / name for name in ("entities.dict", "relations.dict", "ent_id2smiles.csv", "ent_id2seq.csv")]
    paths += [root / "var_data" / config["dataset"] / name for name in
              ("train.tsv", "train_neg.tsv", "valid.tsv", "valid_neg.tsv", "test.tsv", "test_neg.tsv")]
    paths += [root / config["self_drug_embed_path"], root / config["self_protein_embed_path"], root / "var_models" / config["load_kge_model"]]
    return paths


def environment(device):
    import torch
    import dgl
    import importlib.metadata
    packages = {}
    for name in ("torch", "dgl", "dgllife", "fair-esm", "numpy", "scikit-learn", "rdkit-pypi", "pandas"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        gpu_driver = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"],
                                             universal_newlines=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        gpu_driver = None
    return dict(python_executable=sys.executable, python=sys.version, platform=platform.platform(), packages=packages,
                torch=torch.__version__, dgl=dgl.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device="cuda:{}".format(device) if device >= 0 else "cpu", visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                gpu_name=torch.cuda.get_device_name(device) if device >= 0 else None, gpu_driver=gpu_driver)


def worker(options):
    root = options.root.resolve()
    archive = json.loads((HERE / "configs/original_full" / (options.datasets[0] + ".json")).read_text(encoding="utf-8"))
    required = inputs_for(root, archive)
    missing = [str(p) for p in required if not p.is_file() or not p.stat().st_size]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))
    pipeline, edits, source = load_pipeline()
    import torch
    config = vars(pipeline.add_args(argparse.ArgumentParser()).parse_args([]))
    config.update(archive)
    variant = options.variants[0]
    raw_device = archive["device"]
    device = options.device if options.device is not None else int(str(raw_device).split(":")[-1])
    if device >= 0 and (not torch.cuda.is_available() or device >= torch.cuda.device_count()):
        raise ValueError("CUDA index unavailable")
    if device == 1:
        raise ValueError("GPU 1 is not permitted for this batch")
    config.update(device=device, seed=options.seeds[0], load_self_model=None, load_rel_model=None,
                  load_tuned_rel_model=None, kge_psd_filename=None, self_psd_filename=None,
                  historical_variant=variant, historical_joint=False, historical_joint_pilot=not options.no_joint_pilot,
                  historical_protocol=PROTOCOL, historical_root=str(root),
                  historical_relation_parity_only=options.relation_parity_only,
                  historical_numeric_guard=not options.no_numeric_guard,
                  historical_paired_joint=options.paired_joint)
    if variant == "b1":
        config.update(use_reliable_pseudo=False, s2r_distill=False, relation_valid_rollback=False,
                      gate_pseudo_sample_weight=1., gate_free=True)
    if variant == "b2":
        config.update(use_reliable_pseudo=False, s2r_distill=False, relation_valid_rollback=False)
    if options.joint_from_s4_inputs:
        if variant != "full" or archive["dataset"] != "ago_10shots_0" or not options.no_joint_pilot:
            raise ValueError("S4 replay requires AGO0 full and --no-joint-pilot")
        if not options.joint_from_s4_inputs.is_file():
            raise FileNotFoundError(str(options.joint_from_s4_inputs))
        config.update(historical_joint=not options.paired_joint, historical_joint_pilot=False,
                      gatefix_replay_s4=str(options.joint_from_s4_inputs.resolve()))
    observed_environment = environment(device)
    config["historical_environment"] = observed_environment
    sources = source_hashes()
    codehash = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    if options.check_only:
        print(json.dumps(dict(success=True, inputs=len(required), patches=len(edits), codehash=codehash,
                              environment=observed_environment), ensure_ascii=False, indent=2))
        return 0
    task = options.output_root / archive["dataset"] / ("seed_{}".format(options.seeds[0])) / variant
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "_" + str(time.time_ns() % 10 ** 9)
    output = task / stamp
    started = time.monotonic()
    (output / "models").mkdir(parents=True, exist_ok=False)
    (output / "pkls").mkdir()
    config.update(historical_output=str(output), historical_models=str(output / "models"), historical_pkls=str(output / "pkls"))
    provenance = dict(protocol=PROTOCOL, dataset=archive["dataset"], variant=variant, seed=options.seeds[0],
                      environment=observed_environment, config=config, source_sha256=sources, source_edits=edits,
                      input_sha256={str(p.relative_to(root)).replace("\\", "/"): sha256(p) for p in required},
                      config_sha256=sha256(HERE / "configs/original_full" / (archive["dataset"] + ".json")),
                      numeric_evidence_sha256=numeric_evidence_hash(),
                      historical_source="std_main.py.before_self_rng_fix_20260825",
                      historical_source_sha256=sha256(HERE / "source_basis/std_main.py"),
                      intended_historical_protocol=True,
                      preserved_controls="original global RNG stream, Cartesian list/random.sample, natural shuffle/tail batches, relative 3% early stop, original epoch caps and stage state/event rules",
                      method_differences="B1 hard transfer/joint legacy 8h Gate; B2 only natural genuine labels; no shared-init or fixed-step controls added")
    provenance["gatefix"] = "Both paired arms restore strict validation-best complete S4 state, refresh expert validation, then authorize and test that same state. Original historical Full results are preserved in their separate output directory."
    if options.joint_from_s4_inputs:
        provenance["saved_post_s3_input_sha256"] = sha256(options.joint_from_s4_inputs)
    provenance["fingerprint"] = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    (output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "patched_std_main.py").write_text(source, encoding="utf-8")
    os.chdir(str(root))
    sys.argv = ["historical_full.py", "--dataset", archive["dataset"], "--device", str(device)]
    os.environ.setdefault("DGLBACKEND", "pytorch")
    print("[historical-run] variant={} dataset={} seed={} output={}".format(variant, archive["dataset"], options.seeds[0], output), flush=True)
    from historical_support import RelationParityComplete
    try:
        pipeline.main(argparse.Namespace(**config), "historical_" + stamp)
    except RelationParityComplete:
        (output / "parity_complete.json").write_text(json.dumps(dict(success=True, fingerprint=provenance["fingerprint"],
            purpose="original input prep and initial Relation historical numeric parity; no candidate generation or Full completion claimed")), encoding="utf-8")
        return 0
    result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    result["fingerprint"] = provenance["fingerprint"]
    result["wall_seconds"] = time.monotonic() - started
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if options.paired_joint or (variant == "full" and archive["dataset"] == "ago_10shots_0" and not options.no_joint_pilot):
        if not (output / "paired_result.json").is_file():
            raise RuntimeError("Required joint pilot did not complete")
    (output / "completed.json").write_text(json.dumps(dict(success=True, fingerprint=provenance["fingerprint"])), encoding="utf-8")
    print("[historical-ok] returned_test={} reported_opt_test_aupr={} output={}".format(
        result["historical_event"]["returned_test"], result["historical_event"]["reported_opt_test_aupr"], output), flush=True)
    return 0


def completed_attempt(task, options, dataset, variant, seed):
    sources = source_hashes()
    for marker in sorted(task.glob("*/completed.json"), reverse=True):
        try:
            complete = json.loads(marker.read_text(encoding="utf-8"))
            provenance = json.loads((marker.parent / "provenance.json").read_text(encoding="utf-8"))
            result = json.loads((marker.parent / "result.json").read_text(encoding="utf-8"))
            if not complete.get("success") or complete["fingerprint"] != provenance["fingerprint"] or result["fingerprint"] != complete["fingerprint"]:
                continue
            if provenance["protocol"] != PROTOCOL or provenance["source_sha256"] != sources:
                continue
            if (provenance["dataset"], provenance["variant"], provenance["seed"]) != (dataset, variant, seed):
                continue
            if provenance["config"].get("historical_paired_joint", False) != options.paired_joint:
                continue
            if provenance["config"].get("historical_numeric_guard") != (not options.no_numeric_guard):
                continue
            if options.relation_parity_only:
                continue
            if provenance["numeric_evidence_sha256"] != numeric_evidence_hash():
                continue
            if provenance["config_sha256"] != sha256(HERE / "configs/original_full" / (dataset + ".json")):
                continue
            if any(sha256(options.root / name) != expected for name, expected in provenance["input_sha256"].items()):
                continue
            required = ("final_state.pth", "final_state_valid_predictions.csv", "final_state_test_predictions.csv")
            if not all((marker.parent / name).is_file() for name in required):
                continue
            if (options.paired_joint or (variant == "full" and dataset == "ago_10shots_0" and not options.no_joint_pilot)) and not (marker.parent / "paired_result.json").is_file():
                continue
            if options.paired_joint:
                paired = json.loads((marker.parent / "paired_result.json").read_text())
                if not all(paired.get(k) for k in ("identical_gate_init", "identical_complete_initial_state", "identical_training_dataset", "frozen_esm_kg_identical")):
                    continue
                if not all(paired[k].get("primary_record") == "corrected_evaluation" for k in ("frozen", "joint")):
                    continue
                if not (marker.parent / "joint/final_state.pth").is_file():
                    continue
            return marker.parent
        except (OSError, KeyError, ValueError):
            continue
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--device", type=int, help="Default uses the archived per-fold device; GPU 1 is prohibited")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--no-joint-pilot", action="store_true")
    parser.add_argument("--relation-parity-only", action="store_true", help="Original full input prep and initial Relation numeric parity, then stop before candidates")
    parser.add_argument("--no-numeric-guard", action="store_true", help="Explicitly disable historical numeric assertions; protocol flag is recorded")
    parser.add_argument("--paired-joint", action="store_true", help="Run frozen and joint S4 on identical inputs for every fold, with identical validation-based state selection")
    parser.add_argument("--joint-from-s4-inputs", type=Path, help="Replay only AGO0 joint S4 from the saved original post-S3 experts/RNG")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if not (HERE / "configs/historical_numeric_evidence.json").is_file():
        # The private log-based parity test is separate from paired-arm checks.
        options.no_numeric_guard = True
    if options.paired_joint and options.variants != ["full"]:
        parser.error("--paired-joint requires --variants full")
    if (options.device is not None and (options.device < -1 or options.device == 1)) or any(not 0 <= s < 2 ** 31 for s in options.seeds):
        parser.error("Invalid device or seed")
    options.root = options.root.resolve()
    options.output_root = (options.output_root or options.root / "output/paired_joint15_20261130").resolve()
    os.environ.setdefault("DGLBACKEND", "pytorch")
    if options._worker:
        return worker(options)
    jobs = [(d, v, s) for d in options.datasets for s in options.seeds for v in options.variants]
    if not options.execute and not options.check_only:
        print(json.dumps(dict(tasks=len(jobs), jobs=jobs, output_root=str(options.output_root), protocol=PROTOCOL,
                              ago0_full_joint=not options.no_joint_pilot), indent=2))
        return 0
    summary = []
    options.output_root.mkdir(parents=True, exist_ok=True)
    for index, (dataset, variant, seed) in enumerate(jobs, 1):
        task = options.output_root / dataset / ("seed_{}".format(seed)) / variant
        if options.resume and not options.check_only:
            previous = completed_attempt(task, options, dataset, variant, seed)
            if previous:
                print("[resume] " + str(previous), flush=True)
                summary.append(dict(dataset=dataset, variant=variant, seed=seed, resumed=str(previous), exit_code=0))
                continue
        command = [sys.executable, "-u", str(HERE / "run_historical.py"), "--_worker", "--root", str(options.root),
                   "--output-root", str(options.output_root), "--datasets", dataset, "--variants", variant,
                   "--seeds", str(seed)]
        if options.device is not None:
            command += ["--device", str(options.device)]
        if options.joint_from_s4_inputs:
            command += ["--joint-from-s4-inputs", str(options.joint_from_s4_inputs)]
        for name in ("check_only", "no_joint_pilot", "relation_parity_only", "no_numeric_guard", "paired_joint"):
            if getattr(options, name):
                command.append("--" + name.replace("_", "-"))
        if options.check_only:
            return subprocess.call(command)
        task.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "_" + str(time.time_ns() % 10 ** 9)
        logfile = task / ("launcher_" + stamp + ".log")
        print("[job {}/{}] {} {} seed={} log={}".format(index, len(jobs), dataset, variant, seed, logfile), flush=True)
        with logfile.open("x", encoding="utf-8") as stream:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, bufsize=1)
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    stream.write(line)
                    stream.flush()
                status = process.wait()
            except KeyboardInterrupt:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        summary.append(dict(dataset=dataset, variant=variant, seed=seed, exit_code=status, logfile=str(logfile)))
        if status:
            break
    path = options.output_root / ("batch_" + time.strftime("%Y%m%dT%H%M%S", time.gmtime()) + "_" + str(os.getpid()) + ".json")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return int(any(r["exit_code"] for r in summary))


if __name__ == "__main__":
    raise SystemExit(main())
