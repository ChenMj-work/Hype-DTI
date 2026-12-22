"""Keep historical event metrics separate from extra final retained-state predictions."""
import csv
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from historical_support import capture_rng, restore_rng, compact_state, restore_compact, write_json


def predict(model, batches, args, gate):
    model.eval()
    result = dict(ids=[], labels=[], probabilities={}, classes={}, logits={})
    from esm_model import HybridSelfModel
    with torch.no_grad():
        for batch in batches:
            smiles, proteins, labels, heads, tails = batch[:5]
            smiles = HybridSelfModel._move_inputs(smiles, args.device)
            proteins = HybridSelfModel._move_inputs(proteins, args.device)
            heads, tails = heads.to(args.device), tails.to(args.device)
            if gate:
                final, _ = model._forward_with_aux(heads, tails, smiles, proteins, args)
                logits = dict(gate=final, self=model.self_model(smiles, proteins), relation=model.relation_model(heads, tails))
            else:
                logits = dict(self=model(smiles, proteins))
            result["ids"].extend(zip(heads.cpu().tolist(), tails.cpu().tolist()))
            result["labels"].extend(labels.tolist())
            for name, values in logits.items():
                result["probabilities"].setdefault(name, []).extend(values.softmax(1)[:, 1].cpu().tolist())
                result["classes"].setdefault(name, []).extend(values.argmax(1).cpu().tolist())
                result["logits"].setdefault(name, []).extend(values.cpu().tolist())
    return result


def metrics(pred):
    return {name: dict(acc=float(accuracy_score(pred["labels"], pred["classes"][name])),
                       auc=float(roc_auc_score(pred["labels"], probabilities)),
                       aupr=float(average_precision_score(pred["labels"], probabilities)))
            for name, probabilities in pred["probabilities"].items()}


def export_final(model, valid_loader, test_loader, valid_triples, test_triples, args, fun, returned_test, opt_test_aupr):
    rng = capture_rng()
    try:
        return _export(model, valid_loader, test_loader, valid_triples, test_triples, args, fun, returned_test, opt_test_aupr)
    finally:
        restore_rng(rng)


def _export(model, valid_loader, test_loader, valid_triples, test_triples, args, fun, returned_test, opt_test_aupr):
    output = Path(args.model_path).parent
    gate = "projector" in fun
    decision = getattr(model, "historical_deployment", {"predictor": "self" if not gate else "gate", "rule": "historical_raw"})
    result = dict(variant=args.historical_variant, joint=args.historical_joint, dataset=args.dataset, seed=args.seed,
                  protocol=args.historical_protocol, primary_record="historical_event",
                  historical_event=dict(returned_test=dict(zip(("acc", "auc", "aupr"), map(float, returned_test))),
                                         reported_opt_test_aupr=float(opt_test_aupr), deployment=decision,
                                         note="Original local return tuple and separately printed opt_test_aupr; these can refer to different events. No final-state metric replaces them."),
                  expert_gradient_boundary=("legacy_joint_train_mode" if args.historical_variant == "b1" else
                    ("joint_eval_mode" if args.historical_joint else "frozen_eval_mode")) if gate else "trainable_self",
                  environment=args.historical_environment)
    if hasattr(model, "gatefix_selection"):
        result["primary_record"] = "corrected_evaluation"
        result["corrected_evaluation"] = dict(model.gatefix_selection,
            deployment=decision, deployment_test=dict(zip(("acc", "auc", "aupr"), map(float, returned_test))),
            note="Gate and expert authorization use the same restored validation-selected S4 state; the old stale-cache result is preserved only in the old output directory.")
        result["historical_event"]["note"] = "Compatibility fields from this corrected run; not an unchanged historical reproduction. Both test AUPR fields now refer to the selected deployment state."
    valid_pred = None
    validation_best = None
    for split, batches, triples in (("valid", valid_loader, valid_triples), ("test", test_loader, test_triples)):
        pred = predict(model, batches, args, gate)
        if pred["ids"] != [(h, t) for h, _, t in triples]:
            raise RuntimeError("Final-state predictions out of identity order")
        raw = metrics(pred)
        if gate:
            if split == "valid":
                validation_best = "self" if raw["self"]["aupr"] > raw["relation"]["aupr"] else "relation"
            for name, choice in (("historical_deployment_on_final_state", decision["predictor"]), ("validation_best_expert_on_final_state", validation_best)):
                pred["probabilities"][name] = pred["probabilities"][choice]
                pred["classes"][name] = pred["classes"][choice]
            margins = [((s[1] - s[0]) + (r[1] - r[0])) / 2 for s, r in zip(pred["logits"]["self"], pred["logits"]["relation"])]
            pred["probabilities"]["equal_logit_on_final_state"] = torch.tensor(margins, dtype=torch.float64).sigmoid().tolist()
            pred["classes"]["equal_logit_on_final_state"] = [int(p > .5) for p in pred["probabilities"]["equal_logit_on_final_state"]]
        result["final_state_" + split] = metrics(pred)
        with (output / ("final_state_" + split + "_predictions.csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            names = list(pred["probabilities"])
            writer.writerow(["row", "head_id", "relation_id", "tail_id", "label"] + [n + "_probability" for n in names] + [n + "_class" for n in names])
            for i, (h, r, t) in enumerate(triples):
                writer.writerow([i, h, r, t, pred["labels"][i]] + [pred["probabilities"][n][i] for n in names] + [pred["classes"][n][i] for n in names])
        if split == "valid":
            valid_pred = pred
    runtime_names = ("anchor_mode", "anchor_prior_is_self", "adaptive_non_prior_budget", "adaptive_budget_stats", "adaptive_regularization_regime",
                     "complement_reliability", "complement_reliability_stats", "local_competence_bank", "local_competence_weak_win", "local_competence_anchor_win", "local_competence_stats")
    payload = dict(format_version=1, variant=args.historical_variant, joint=args.historical_joint, state=compact_state(model),
                   config={k: str(v) if k == "device" else v for k, v in vars(args).items()}, deployment=decision,
                   self_kwargs=model.self_model.kwargs if gate else model.kwargs,
                   relation_kwargs=model.relation_model.kwargs if gate else None,
                   gate_kwargs=model.kwargs if gate else None,
                   gate_runtime={n: getattr(model, n) for n in runtime_names} if gate else None,
                   frozen_inputs="Same identified public ESM/KG; no claim this final state generated historical_event metrics")
    if hasattr(model, "gatefix_selection"):
        payload["gatefix_selection"] = model.gatefix_selection
    path = output / "final_state.pth"
    torch.save(payload, str(path))
    from esm_model import HybridSelfModel, RelationModel
    own = payload["self_kwargs"]
    public_esm = model.self_model.graph_branch.esm_model if gate else model.graph_branch.esm_model
    intrinsic = HybridSelfModel(own["hidden_dim"], public_esm, own["drug_embed_dim"], own["protein_embed_dim"], own["self_embed_dropout"]).to(args.device)
    if gate:
        relation = RelationModel(payload["relation_kwargs"]["entity_dim"], model.relation_model.entity_embeddings.detach()).to(args.device)
        if args.historical_variant == "b1":
            from legacy_gate import LegacyHybridGate as Gate
        else:
            from esm_model import GateModel as Gate
        clone = Gate(relation, intrinsic, payload["gate_kwargs"]["if_double_layer"]).to(args.device)
        for name, value in payload["gate_runtime"].items():
            setattr(clone, name, value)
    else:
        clone = intrinsic
    saved = torch.load(str(path), map_location="cpu")
    restore_compact(clone, saved["state"])
    actual = predict(clone, valid_loader, args, gate)
    key = "gate" if gate else "self"
    error = max(abs(a - b) for a, b in zip(valid_pred["probabilities"][key], actual["probabilities"][key]))
    if error > 1e-6:
        raise RuntimeError("Final-state checkpoint reload mismatch " + str(error))
    result["final_state_reload_max_probability_error"] = error
    write_json(output / "result.json", result)
    print("[historical-result] returned_test={} reported_opt_test_aupr={} final_state_test={}".format(
        result["historical_event"]["returned_test"], opt_test_aupr, result["final_state_test"]), flush=True)
    return result
