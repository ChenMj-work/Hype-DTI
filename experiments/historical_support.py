"""Noninterfering provenance for the archived historical training protocol."""
import csv
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


class RelationParityComplete(Exception):
    pass


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state().clone(),
                cuda=[v.clone() for v in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def compact_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if "esm_model." not in k and not k.endswith("entity_embeddings")}


def restore_compact(model, state):
    mismatch = model.load_state_dict(state, strict=False)
    allowed = lambda k: "esm_model." in k or k.endswith("entity_embeddings")
    if mismatch.unexpected_keys or any(not allowed(k) for k in mismatch.missing_keys):
        raise RuntimeError("Unexpected checkpoint state mismatch: " + str(mismatch))


def tensor_hash(items):
    digest = hashlib.sha256()
    for name, tensor in items:
        value = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode())
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def stage_started(model, dataset, args, fun):
    # No new random calls or loader iterations are allowed here.
    model.historical_started = time.monotonic()
    model.historical_history = []
    model.historical_test_events = []
    samples = getattr(dataset, "samples", [])
    model.historical_dataset_sha256 = hashlib.sha256(json.dumps(samples, separators=(",", ":"), default=float).encode()).hexdigest()
    model.historical_initial_sha256 = tensor_hash(sorted(compact_state(model).items()))
    write_json(Path(args.model_path) / (fun + ".initial.json"), dict(stage=fun,
               initial_trainable_state_sha256=model.historical_initial_sha256,
               dataset_samples_sha256=model.historical_dataset_sha256, natural_records=len(dataset),
               batch_size=args.train_batch_size, natural_tail_batch=True, no_generic_best_restore=True))
    print("[{}] stage={} started natural_records={} batch_size={}".format(time.strftime("%Y-%m-%d %H:%M:%S"), fun, len(dataset), args.train_batch_size), flush=True)


def epoch_record(model, args, fun, epoch, loss, valid, batches):
    row = dict(epoch=epoch, sum_batch_loss=float(loss.detach().cpu()) if torch.is_tensor(loss) else float(loss),
               valid=dict(zip(("acc", "auc", "aupr"), map(float, valid))), natural_updates=len(batches),
               natural_records=len(batches.dataset), elapsed_seconds=time.monotonic() - model.historical_started)
    model.historical_history.append(row)
    if args.historical_variant == "full" and not args.historical_joint and args.historical_numeric_guard:
        evidence = json.loads((HERE / "configs/historical_numeric_evidence.json").read_text(encoding="utf-8"))[args.dataset]
        if fun == "train_relation_pure":
            expected = evidence["relation_epochs"]
            if epoch >= len(expected):
                raise RuntimeError("Historical Relation has extra epoch " + str(epoch))
            reference = expected[epoch]
            if abs(row["sum_batch_loss"] - reference["loss"]) > 1e-5 or any(
                    format(value, ".4f") != format(reference[key], ".4f") for key, value in zip(("acc", "auc", "aupr"), valid)):
                raise RuntimeError("Historical Relation numeric guard failed: actual={} expected={}".format(row, reference))
        if fun == "train_self" and epoch == 0:
            if abs(row["sum_batch_loss"] - evidence["first_self_loss"]) > 1e-4:
                raise RuntimeError("Historical Self first-loss guard failed: actual={} expected={}".format(row["sum_batch_loss"], evidence["first_self_loss"]))
            if args.dataset == "ago_10shots_0" and tuple(format(v, ".4f") for v in valid) != ("0.6250", "0.7900", "0.8152"):
                raise RuntimeError("Historical AGO0 Self first validation guard failed: " + str(valid))
    print("[{}] stage={} Epoch {} loss:{:.6f} valid acc:{:.6f}, auc:{:.6f}, aupr:{:.6f}".format(
          time.strftime("%Y-%m-%d %H:%M:%S"), fun, epoch, row["sum_batch_loss"], *valid), flush=True)
    write_json(Path(args.model_path) / (fun + ".history.json"), dict(stage=fun, history=model.historical_history,
               selection="original historical stage rules; no additional checkpoint selection"))


def capture_gate_valid_event(model, args, epoch, valid):
    torch.save(dict(state=compact_state(model), epoch=epoch, valid=dict(zip(("acc", "auc", "aupr"), map(float, valid))),
                    event="strict raw validation best; recorded only, not restored"),
               str(Path(args.model_path) / "gate_valid_best_event.pth"))


def capture_test_event(model, args, fun, epoch, valid, test):
    if "projector" not in fun:
        return
    filename = "gate_es_event_epoch_{}.pth".format(epoch)
    row = dict(epoch=epoch, valid=dict(zip(("acc", "auc", "aupr"), map(float, valid))),
               test=dict(zip(("acc", "auc", "aupr"), map(float, test))), checkpoint=filename,
               event="original relative-improvement if_opt test evaluation; not a new test-selected checkpoint")
    model.historical_test_events.append(row)
    torch.save(dict(state=compact_state(model), metadata=row), str(Path(args.model_path) / filename))
    write_json(Path(args.model_path) / "gate_test_events.json", model.historical_test_events)


def stage_finished(model, args, fun, test, opt_test_aupr):
    if args.historical_variant == "full" and not args.historical_joint and args.historical_numeric_guard and fun == "train_relation_pure":
        expected = json.loads((HERE / "configs/historical_numeric_evidence.json").read_text(encoding="utf-8"))[args.dataset]["relation_epochs"]
        if len(model.historical_history) != len(expected):
            raise RuntimeError("Historical Relation stopped at a different epoch count")
    write_json(Path(args.model_path) / (fun + ".final.json"), dict(stage=fun,
               final_trainable_state_sha256=tensor_hash(sorted(compact_state(model).items())),
               initial_trainable_state_sha256=model.historical_initial_sha256,
               dataset_samples_sha256=model.historical_dataset_sha256,
               returned_test=dict(zip(("acc", "auc", "aupr"), map(float, test))),
               reported_opt_test_aupr=float(opt_test_aupr), history=model.historical_history,
               test_events=model.historical_test_events,
               wall_seconds=time.monotonic() - model.historical_started,
               note="returned event metrics and final retained state are distinct historical records"))
    if args.historical_relation_parity_only and fun == "train_relation_pure":
        print("[parity-complete] original initial Relation procedure completed; stopped before candidate generation", flush=True)
        raise RelationParityComplete()


def resolve_model(args, name, kge=False):
    path = Path(name)
    if path.is_absolute():
        return str(path)
    return str(Path(args.historical_root) / "var_models" / ("" if kge else args.dataset) / name)
