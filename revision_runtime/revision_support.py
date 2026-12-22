"""Runtime IO and checkpoint checks for the isolated server pipeline."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from revision_core import *


def isolate_device(device):
    """Set visibility before importing the pipeline, including direct CPU runs."""
    if device < 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        return -1
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    if inherited is None:
        physical = str(device)
    else:
        visible = [token.strip() for token in inherited.split(",") if token.strip()]
        if device >= len(visible):
            raise ValueError("Device index is outside CUDA_VISIBLE_DEVICES; use the launcher for physical GPU IDs")
        physical = visible[device]
    if physical == "1" or physical == "-1":
        raise ValueError("Physical GPU 1 is unavailable, or the selected allocation disables CUDA")
    os.environ["CUDA_VISIBLE_DEVICES"] = physical
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return 0


def seed_stage(seed, stage):
    import numpy as np
    import torch
    import dgl
    value = stage_seed(seed, stage)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    dgl.seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    return value


def is_esm_parameter(name):
    return name.startswith("esm_model.") or ".esm_model." in name


def clone_trainable_state(model):
    # Includes frozen experts and entity vectors; public ESM weights are excluded.
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()
            if not is_esm_parameter(name)}


def restore_state(model, state):
    incompatible = model.load_state_dict(state, strict=False)
    missing = [name for name in incompatible.missing_keys if not is_esm_parameter(name)]
    if missing or incompatible.unexpected_keys:
        raise ValueError("Checkpoint mismatch: {} / {}".format(missing, incompatible.unexpected_keys))


def collect_gate(model, dataloader, args, triples, id2entity, id2relation):
    import torch
    model.eval()
    rows, cursor = [], 0
    with torch.no_grad():
        for batch in dataloader:
            smiles, sequences = model._move_self_inputs(batch[0], batch[1], args.device)
            heads, tails = batch[3].to(args.device), batch[4].to(args.device)
            gate, aux = model._forward_with_aux(heads, tails, smiles, sequences, args)
            # Fallback/evaluate_experts uses the original expert logits. The
            # bounded logits in aux[res_*] belong only to the gate's fusion.
            outputs = {"gate": gate, "self": aux["raw_self"], "relation": aux["raw_relation"]}
            self_margin = outputs["self"][:, 1] - outputs["self"][:, 0]
            relation_margin = outputs["relation"][:, 1] - outputs["relation"][:, 0]
            margin = 0.5 * (self_margin + relation_margin)
            probabilities = {key: torch.softmax(value, dim=1)[:, 1].cpu().tolist() for key, value in outputs.items()}
            predictions = {key: value.argmax(1).cpu().tolist() for key, value in outputs.items()}
            probabilities["equal_logit"] = torch.sigmoid(margin).cpu().tolist()
            predictions["equal_logit"] = (margin > 0).long().cpu().tolist()
            for index, y in enumerate(batch[2].tolist()):
                h, r, t = triples[cursor]
                if h != int(batch[3][index]) or t != int(batch[4][index]):
                    raise AssertionError("DataLoader prediction order differs from split order")
                row = {"idx": cursor, "head_id": h, "relation_id": r, "tail_id": t,
                       "head": id2entity[h], "relation": id2relation[r], "tail": id2entity[t], "label": y}
                for key in ("gate", "self", "relation", "equal_logit"):
                    row["prob_" + key] = probabilities[key][index]
                    row["pred_" + key] = predictions[key][index]
                row["prob_pos"] = row["prob_gate"]
                rows.append(row)
                cursor += 1
    if cursor != len(triples):
        raise AssertionError("Prediction count differs from split")
    return rows


def row_metrics(rows, predictor):
    return metrics([row["label"] for row in rows], [row["prob_" + predictor] for row in rows],
                   [row["pred_" + predictor] for row in rows])


def write_rows(path, rows):
    import csv
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


GATE_RUNTIME = ("anchor_mode", "anchor_prior_is_self", "adaptive_non_prior_budget", "adaptive_budget_stats",
                "adaptive_regularization_regime", "complement_reliability", "complement_reliability_stats",
                "local_competence_bank", "local_competence_weak_win", "local_competence_anchor_win", "local_competence_stats")


def load_revision_checkpoint(path, esm_model, device):
    import torch
    from esm_model import RelationModel, HybridSelfModel, GateModel
    payload = torch.load(str(path), map_location=device)
    if payload["format"] != PROTOCOL:
        raise ValueError("Unsupported revision checkpoint")
    state = payload["state_dict"]
    relation = RelationModel(payload["relation_kwargs"]["entity_dim"], state["relation_model.entity_embeddings"])
    kw = payload["self_kwargs"]
    intrinsic = HybridSelfModel(kw["hidden_dim"], esm_model, kw["drug_embed_dim"], kw["protein_embed_dim"], kw["self_embed_dropout"])
    model = GateModel(relation, intrinsic, payload["gate_kwargs"]["if_double_layer"]).to(device)
    restore_state(model, state)
    for name, value in payload["runtime"].items():
        setattr(model, name, value.to(device) if torch.is_tensor(value) else value)
    model.deployment_selection = payload["deployment"]
    return model, payload


def finalize_gate(model, args, valid_loader, test_loader, valid_triples, test_triples, entities, relations, selection):
    import torch
    from revision_rules import authorize_gate
    run_dir = Path(args.revision_run_dir)
    valid = collect_gate(model, valid_loader, args, valid_triples, entities, relations)
    test = collect_gate(model, test_loader, args, test_triples, entities, relations)
    valid_metrics = {key: row_metrics(valid, key) for key in ("gate", "self", "relation", "equal_logit")}
    test_metrics = {key: row_metrics(test, key) for key in valid_metrics}
    experts = {key: tuple(valid_metrics[key][metric] for metric in ("acc", "auc", "aupr")) for key in ("self", "relation")}
    gate_values = tuple(valid_metrics["gate"][metric] for metric in ("acc", "auc", "aupr"))
    replayed = authorize_gate(gate_values, experts, args, len(valid))
    if any(replayed[field] != selection[field] for field in ("predictor", "fallback_expert", "rule")):
        raise AssertionError("Serialized authorization differs from pipeline authorization")
    selected_metrics = json.loads((run_dir / "train_projector.selection.json").read_text(encoding="utf-8"))["valid_metrics"]
    assert_metric_tuple(tuple(valid_metrics["gate"][key] for key in ("acc", "auc", "aupr")), selected_metrics)
    best_expert = "self" if valid_metrics["self"]["aupr"] > valid_metrics["relation"]["aupr"] else "relation"
    policies = {"deployed": selection["predictor"], "always_gate": "gate", "validation_best_expert": best_expert,
                "fallback_rule_expert": selection["fallback_expert"], "equal_logit": "equal_logit", "self": "self", "relation": "relation"}
    model.deployment_selection = selection
    runtime = {name: getattr(model, name) for name in GATE_RUNTIME if hasattr(model, name)}
    runtime = {name: value.detach().cpu() if torch.is_tensor(value) else value for name, value in runtime.items()}
    checkpoint = run_dir / "models/final_gate.pth"
    payload = {"format": PROTOCOL, "state_dict": clone_trainable_state(model), "config": vars(args),
               "runtime": runtime, "deployment": selection, "relation_kwargs": model.relation_model.kwargs,
               "self_kwargs": model.self_model.kwargs, "gate_kwargs": model.kwargs}
    payload["config"] = {key: str(value) if key == "device" else value for key, value in vars(args).items()}
    torch.save(payload, str(checkpoint))
    # Reconstruct a fresh model sharing only the external public ESM backbone.
    rng_python, rng_numpy, rng_torch = random.getstate(), None, torch.get_rng_state()
    import numpy as np
    rng_numpy = np.random.get_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        esm_backbone = model.self_model.graph_branch.esm_model
        reloaded, _ = load_revision_checkpoint(checkpoint, esm_backbone, args.device)
        max_error = 0.0
        for original, loader, triples in ((valid, valid_loader, valid_triples), (test, test_loader, test_triples)):
            repeated = collect_gate(reloaded, loader, args, triples, entities, relations)
            for left, right in zip(original, repeated):
                if any(left[key] != right[key] for key in ("head_id", "relation_id", "tail_id", "label")):
                    raise AssertionError("Checkpoint reload identity/label mismatch")
                for key in ("gate", "self", "relation", "equal_logit"):
                    error = abs(left["prob_" + key] - right["prob_" + key])
                    if not math.isfinite(error) or error > 1e-6 or left["pred_" + key] != right["pred_" + key]:
                        raise AssertionError("Checkpoint reload prediction mismatch: " + str(error))
                    max_error = max(max_error, error)
        del reloaded
    finally:
        random.setstate(rng_python)
        np.random.set_state(rng_numpy)
        torch.set_rng_state(rng_torch)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
    write_rows(run_dir / "gate_valid.csv", valid)
    write_rows(run_dir / "gate_test.csv", test)
    result = {"protocol": args.revision_protocol, "dataset": args.dataset, "seed": args.seed,
              "variant": args.revision_variant, "fingerprint": args.revision_fingerprint,
              "reference_config": args.revision_reference_config, "selection": selection,
              "policies": {name: {"predictor": predictor, "valid": valid_metrics[predictor], "test": test_metrics[predictor]}
                           for name, predictor in policies.items()},
              "checkpoint": str(checkpoint), "reload_max_probability_error": max_error}
    write_json(run_dir / "result.json", result)
    chosen = test_metrics[selection["predictor"]]
    return chosen["acc"], chosen["auc"], chosen["aupr"]


def entry():
    parser = argparse.ArgumentParser(description="Run one isolated revision experiment using its exact Our config.")
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    cli = parser.parse_args()
    if not 0 <= cli.seed <= 0x7FFFFFFF:
        parser.error("Seed must be in [0, 2147483647] for DGL compatibility")
    cli.device = isolate_device(cli.device)
    root = cli.project_root.resolve()
    manifest = json.loads((root / "configs/revision/full_runs.json").read_text(encoding="utf-8"))
    matches = [row for row in manifest["runs"] if row["dataset"] == cli.dataset]
    if len(matches) != 1:
        raise ValueError("Dataset is not one of the 15 authoritative Our runs")
    reference = matches[0]
    config_path = root / reference["config_relative"]
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    expected = {"dataset": cli.dataset, "self_encoder": "hybrid_embed", "use_reliable_pseudo": True,
                "s2r_distill": True, "relation_valid_rollback": True, "best_valid_self": True}
    for key, value in expected.items():
        if raw.get(key) != value:
            raise ValueError("Our config does not match expected Full setting: " + key)
    hashes = {name: sha256(root / "var_data" / cli.dataset / name) for name in SPLIT_FILES}
    if hashes != reference["split_sha256"]:
        raise ValueError("Split files differ from the supplied server inventory")
    runtime_files = list(Path(__file__).parent.glob("*.py")) + [Path(__file__).parent / "server_defaults.json"]
    runtime_hashes = {path.name: sha256(path) for path in sorted(runtime_files)}
    mapping_hashes = {name: sha256(root / "var_data" / name) for name in
                      ("entities.dict", "relations.dict", "ent_id2smiles.csv", "ent_id2seq.csv")}
    kge_path = Path(raw["load_kge_model"])
    if not kge_path.is_absolute():
        kge_path = root / "var_models" / kge_path
    feature_paths = [Path(raw[key]) for key in ("self_drug_embed_path", "self_protein_embed_path")]
    feature_paths = [path if path.is_absolute() else root / path for path in feature_paths]
    metadata = {"protocol": PROTOCOL + ("_smoke" if cli.smoke else ""), "dataset": cli.dataset,
                "seed": cli.seed, "variant": cli.variant, "reference_config_sha256": sha256(config_path),
                "manifest_sha256": sha256(root / "configs/revision/full_runs.json"),
                "reference_timestamp": reference["timestamp"],
                "split_sha256": hashes, "runtime_sha256": runtime_hashes,
                "mapping_sha256": mapping_hashes,
                "kge_sha256": sha256(kge_path), "feature_sha256": [sha256(path) for path in feature_paths]}
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    job_dir = cli.output.resolve()
    if cli.resume and job_dir.is_dir():
        for previous in job_dir.glob("*/completed.json"):
            if json.loads(previous.read_text(encoding="utf-8")).get("fingerprint") == fingerprint:
                required = ("result.json", "provenance.json", "gate_valid.csv", "gate_test.csv", "models/final_gate.pth")
                if not all((previous.parent / name).is_file() for name in required):
                    continue
                result = json.loads((previous.parent / "result.json").read_text(encoding="utf-8"))
                if result.get("fingerprint") != fingerprint or result.get("protocol") != metadata["protocol"]:
                    continue
                print("[revision] reused completed matching result:", previous, flush=True)
                return
    import pipeline as base
    args = base.add_args(argparse.ArgumentParser()).parse_args([])
    vars(args).update(raw)
    for key in ("load_self_model", "load_rel_model", "load_tuned_rel_model", "kge_psd_filename", "self_psd_filename"):
        setattr(args, key, None)
    for key in ("baseline", "pure_train", "gate_pure_train", "skip_r2s_pseudo", "aug_pure_train", "save_opt", "save_mul"):
        setattr(args, key, False)
    args.skip_relation_tune = cli.variant == "no_reverse"
    args.self_module_seed = None
    args.seed, args.device = cli.seed, cli.device
    args.save, args.save_diagnostics, args.diagnostics_all_modules = True, True, True
    args.self_drug_embed_path, args.self_protein_embed_path = map(str, feature_paths)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = job_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    args.revision_variant, args.revision_protocol = cli.variant, metadata["protocol"]
    args.revision_candidate_cap = 512 if cli.smoke else None
    args.revision_project_root, args.revision_run_dir = str(root), str(run_dir)
    args.revision_kge_path = str(kge_path.resolve())
    args.revision_reference_config = reference["config_relative"]
    args.revision_fingerprint = fingerprint
    args.revision_audit_metadata = {"config_sha256": metadata["reference_config_sha256"],
        "code_version": fingerprint, "kge_checkpoint_path": args.revision_kge_path,
        "kge_checkpoint_sha256": metadata["kge_sha256"]}
    if cli.smoke:
        args.rel_train_ephs = args.self_train_ephs = args.rel_tune_ephs = args.gate_train_ephs = 1
        args.rel_psd_use_ratio = max(args.rel_psd_use_ratio, 2 / 512)
        args.s2r_distill_pos_ratio = args.s2r_distill_neg_ratio = 2 / 512
        args.s2r_distill_agreement_ratio = 1 / 512
    write_json(run_dir / "provenance.json", dict(metadata, fingerprint=fingerprint, reference=reference))
    os.chdir(root)
    started = time.monotonic()
    base.main(args, stamp)
    if not (run_dir / "result.json").is_file():
        raise RuntimeError("Pipeline ended without its final checkpoint and prediction result")
    write_json(run_dir / "completed.json", {"fingerprint": fingerprint, "wall_seconds": time.monotonic() - started})


if __name__ == "__main__":
    entry()
