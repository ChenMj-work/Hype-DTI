"""Run historical frozen S4 first, then an isolated same-input joint diagnostic."""
import argparse
import copy
import json
from pathlib import Path

import torch
from historical_support import capture_rng, restore_rng, compact_state, restore_compact, tensor_hash, write_json


def install_joint_gate(Gate):
    original_freeze, original_logits = Gate.freeze, Gate._expert_logits

    def freeze(self):
        if getattr(self, "historical_joint", False):
            for name, p in self.self_model.named_parameters():
                p.requires_grad = "esm_model." not in name
            for name, p in self.relation_model.named_parameters():
                p.requires_grad = name != "entity_embeddings"
        else:
            original_freeze(self)

    def logits(self, heads, tails, smiles, proteins):
        if getattr(self, "historical_joint", False):
            return self.self_model(smiles, proteins), self.relation_model(heads, tails)
        return original_logits(self, heads, tails, smiles, proteins)

    Gate.freeze, Gate._expert_logits = freeze, logits


def make_gate(relation, intrinsic, args):
    if args.historical_variant == "b1":
        from legacy_gate import LegacyHybridGate as Gate
    else:
        from esm_model import GateModel as Gate
    model = Gate(relation, intrinsic, args.double_layer)
    model.historical_joint = args.historical_joint
    initial = tensor_hash(sorted((k, v) for k, v in compact_state(model).items()
                                if not k.startswith(("self_model.", "relation_model."))))
    write_json(Path(args.model_path) / "gate_initial.json", dict(sha256=initial, joint=args.historical_joint))
    return model


def run_gate_stage(train_module, args, triples, relation, intrinsic):
    paired = getattr(args, "historical_paired_joint", False)
    pilot = paired or (args.historical_joint_pilot and args.historical_variant == "full" and args.dataset == "ago_10shots_0")
    # Capturing state and hashes consumes no RNG. No extra evaluator or loader
    # iterator is constructed before the historical frozen run has finished.
    rng = capture_rng()
    base_self, base_relation = compact_state(intrinsic), compact_state(relation)
    immutable = lambda: [("KG", relation.entity_embeddings)] + [(n, p) for n, p in intrinsic.named_parameters() if "esm_model." in n]
    immutable_hash = tensor_hash(immutable())
    output = Path(args.historical_output)
    if pilot:
        torch.save(dict(self_state=base_self, relation_state=base_relation, rng=rng, triple_preds=triples,
                        relation_entity_embeddings=relation.entity_embeddings.detach().cpu(), self_kwargs=intrinsic.kwargs,
                        relation_kwargs=relation.kwargs, immutable_sha256=immutable_hash), str(output / "pre_s4_inputs.pth"))
    model, _, _, _ = train_module("train_projector", args, triple_preds=triples, rel_model=relation,
                                  self_model=intrinsic, max_ephs=args.gate_train_ephs)
    if tensor_hash(immutable()) != immutable_hash:
        raise RuntimeError("Historical frozen public ESM/KG changed")
    if not pilot:
        return
    frozen_result = json.loads((output / "result.json").read_text(encoding="utf-8"))
    frozen_gate_init = json.loads((Path(args.model_path) / "gate_initial.json").read_text(encoding="utf-8"))
    frozen_dataset = model.historical_dataset_sha256
    frozen_initial = model.historical_initial_sha256
    if tensor_hash(sorted(compact_state(intrinsic).items())) != tensor_hash(sorted(base_self.items())) or tensor_hash(sorted(compact_state(relation).items())) != tensor_hash(sorted(base_relation.items())):
        raise RuntimeError("Frozen S4 changed expert parameters")
    # No unrelated historical logs are required for a new paired run.
    parity = None
    del model
    restore_compact(intrinsic, base_self)
    restore_compact(relation, base_relation)
    intrinsic.zero_grad(set_to_none=True)
    relation.zero_grad(set_to_none=True)
    restore_rng(rng)
    branch = output / "joint"
    (branch / "models").mkdir(parents=True, exist_ok=False)
    (branch / "pkls").mkdir()
    own = argparse.Namespace(**copy.deepcopy(vars(args)))
    own.model_path, own.pkl_path = str(branch / "models"), str(branch / "pkls")
    own.historical_joint = True
    model, _, _, _ = train_module("train_projector", own, triple_preds=triples, rel_model=relation,
                                  self_model=intrinsic, max_ephs=args.gate_train_ephs)
    if tensor_hash(immutable()) != immutable_hash:
        raise RuntimeError("Joint public ESM/KG changed")
    joint_gate_init = json.loads((branch / "models/gate_initial.json").read_text(encoding="utf-8"))
    if frozen_gate_init["sha256"] != joint_gate_init["sha256"] or frozen_dataset != model.historical_dataset_sha256:
        raise RuntimeError("Frozen/joint S4 starting Gate or supervised identities differ")
    if frozen_initial != model.historical_initial_sha256:
        raise RuntimeError("Frozen/joint complete S4 initial states differ")
    joint_result = json.loads((branch / "result.json").read_text(encoding="utf-8"))
    prior_joint_match = None
    if paired and not all(r.get("primary_record") == "corrected_evaluation" for r in (frozen_result, joint_result)):
        raise RuntimeError("Both paired arms must use the same corrected evaluation")
    write_json(output / "paired_result.json", dict(frozen=frozen_result, joint=joint_result,
               identical_gate_init=True, identical_training_dataset=True, frozen_esm_kg_identical=True,
               identical_complete_initial_state=True, historical_frozen_training_parity=parity,
               preserved_ago0_joint_matches=prior_joint_match,
               evaluation="Both arms restore strict validation-best complete state, refresh expert validation, and apply the same validation-only authorization thresholds."))
    print("[paired-joint-ok] dataset={} frozen_aupr={:.6f} joint_aupr={:.6f}".format(args.dataset,
          frozen_result["corrected_evaluation"]["deployment_test"]["aupr"],
          joint_result["corrected_evaluation"]["deployment_test"]["aupr"]), flush=True)
