#!/usr/bin/env python3
"""Plan or run revision jobs; one worker per explicitly selected GPU."""
import argparse
import concurrent.futures
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path


def main():
    console_lock = threading.Lock()

    def show(message):
        with console_lock:
            print(message, flush=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--datasets", nargs="+", default=["ago_10shots_0", "e-_10shots_0"])
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--variants", nargs="+", default=["full", "no_forward_filter", "no_reverse", "no_outer_rollback"])
    parser.add_argument("--devices", nargs="+", type=int, default=[0],
                        help="Physical GPU IDs, before CUDA remapping; GPU 1 is unavailable on this server.")
    parser.add_argument("--run-root", type=Path, default=Path("output/revision_runs"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Without this flag, print the job plan only.")
    cli = parser.parse_args()
    root = cli.project_root.resolve()
    sys.path.insert(0, str(root / "revision_runtime"))
    from revision_core import PROTOCOL, VARIANTS
    manifest = json.loads((root / "configs/revision/full_runs.json").read_text(encoding="utf-8"))
    references = {row["dataset"]: row for row in manifest["runs"]}
    datasets = list(references) if cli.all_folds else cli.datasets
    if any(dataset not in references for dataset in datasets):
        parser.error("Datasets must be among the 15 exact Our reference folds")
    if any(variant not in VARIANTS for variant in cli.variants):
        parser.error("Unsupported variant")
    for values in (datasets, cli.seeds, cli.variants, cli.devices):
        if len(set(values)) != len(values):
            parser.error("Repeated job-axis values are not allowed")
    if any(not 0 <= seed <= 0x7FFFFFFF for seed in cli.seeds):
        parser.error("Seeds must be in [0, 2147483647] for DGL compatibility")
    if any(device < 0 or device == 1 for device in cli.devices):
        parser.error("GPU 1 is unavailable on this server; select GPU 0 and/or 2.")
    inherited_mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited_mask is not None:
        allowed = {token.strip() for token in inherited_mask.split(",")}
        if any(str(device) not in allowed for device in cli.devices):
            parser.error("Requested physical GPU is outside the inherited CUDA_VISIBLE_DEVICES allocation.")
    run_root = cli.run_root if cli.run_root.is_absolute() else root / cli.run_root
    if cli.smoke:
        run_root = run_root / "smoke"
    jobs = []
    for dataset in datasets:
        for seed in cli.seeds:
            for variant in cli.variants:
                output = run_root / dataset / ("seed_" + str(seed)) / variant
                command = [sys.executable, "-u", str(root / "revision_runtime/revision_support.py"),
                           "--project-root", str(root), "--dataset", dataset, "--seed", str(seed),
                           "--variant", variant, "--output", str(output)]
                if cli.smoke:
                    command.append("--smoke")
                if cli.resume:
                    command.append("--resume")
                jobs.append({"dataset": dataset, "seed": seed, "variant": variant, "output": output, "command": command})
    print("Jobs: {}; GPU workers: {}; protocol: {}".format(len(jobs), len(cli.devices), PROTOCOL + ("_smoke" if cli.smoke else "")), flush=True)
    if not cli.execute:
        for index, job in enumerate(jobs):
            device = cli.devices[index % len(cli.devices)]
            command = job["command"] + ["--device", "0"]
            print("CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={} {}".format(device, shlex.join(command)))
        print("Plan only. Add --execute to run these jobs.")
        return
    # Check the exact reference config paths before any GPU job is dispatched.
    for dataset in datasets:
        if not (root / references[dataset]["config_relative"]).is_file():
            raise FileNotFoundError("Missing authoritative Our config: " + references[dataset]["config_relative"])
    pending = queue.Queue()
    for job in jobs:
        pending.put(job)

    def worker(device):
        statuses = []
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return statuses
            job["output"].mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            log = job["output"] / ("launcher_" + stamp + ".log")
            # Hide other cards even from get_rng_state_all()/manual_seed_all().
            command = job["command"] + ["--device", "0"]
            child_env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device),
                             CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
            prefix = "[GPU {} | {} | seed {} | {}] ".format(device, job["dataset"], job["seed"], job["variant"])
            show(prefix + "start; log=" + str(log))
            with log.open("w", encoding="utf-8", buffering=1) as stream:
                stream.write("[launcher] physical_gpu={} CUDA_VISIBLE_DEVICES={} child_device=cuda:0\n".format(device, device))
                stream.flush()
                with subprocess.Popen(command, cwd=str(root), env=child_env,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
                    for line in process.stdout:
                        stream.write(line)
                        stream.flush()
                        show(prefix + line.rstrip("\n"))
                    returncode = process.wait()
                stream.write("[launcher] exit_code={}\n".format(returncode))
            status = {"dataset": job["dataset"], "seed": job["seed"], "variant": job["variant"], "device": device,
                      "returncode": returncode, "log": str(log)}
            statuses.append(status)
            show(prefix + ("[ok]" if returncode == 0 else "[FAILED exit_code={}]".format(returncode)))
            pending.task_done()
    statuses = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cli.devices)) as pool:
        futures = [pool.submit(worker, device) for device in cli.devices]
        for future in concurrent.futures.as_completed(futures):
            statuses.extend(future.result())
    from revision_core import write_json
    batch_path = run_root / ("batch_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    write_json(batch_path, statuses)
    failed = sum(status["returncode"] != 0 for status in statuses)
    print("Finished {} jobs; failures={}; report={}".format(len(statuses), failed, batch_path))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
