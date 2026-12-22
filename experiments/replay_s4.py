"""Retrain the one-fold joint diagnostic from exactly the archived S4 starting inputs."""
import json
from pathlib import Path

import torch

from historical_support import restore_compact, restore_rng, tensor_hash, write_json


def replay_saved_s4(train_module, args, public_esm):
    from esm_model import HybridSelfModel, RelationModel
    path=Path(args.gatefix_replay_s4)
    saved=torch.load(str(path),map_location="cpu")
    own=saved["self_kwargs"]
    intrinsic=HybridSelfModel(own["hidden_dim"],public_esm,own["drug_embed_dim"],own["protein_embed_dim"],own["self_embed_dropout"]).to(args.device)
    relation=RelationModel(saved["relation_kwargs"]["entity_dim"],saved["relation_entity_embeddings"].to(args.device)).to(args.device)
    restore_compact(intrinsic,saved["self_state"])
    restore_compact(relation,saved["relation_state"])
    immutable=lambda:[("KG",relation.entity_embeddings)]+[(n,p) for n,p in intrinsic.named_parameters() if "esm_model." in n]
    if tensor_hash(immutable())!=saved["immutable_sha256"]:
        raise RuntimeError("Archived joint starting ESM/KG mismatch")
    restore_rng(saved["rng"])
    if getattr(args, "historical_paired_joint", False):
        from gate_stage import run_gate_stage
        run_gate_stage(train_module, args, saved["triple_preds"], relation, intrinsic)
        model = None
    else:
        model,_,_,_=train_module("train_projector",args,triple_preds=saved["triple_preds"],rel_model=relation,self_model=intrinsic,max_ephs=args.gate_train_ephs)
    expected_gate=json.loads((path.parent/"models/gate_initial.json").read_text())["sha256"]
    actual_gate=json.loads((Path(args.model_path)/"gate_initial.json").read_text())["sha256"]
    expected_dataset=json.loads((path.parent/"models/train_projector.initial.json").read_text())["dataset_samples_sha256"]
    actual_initial=json.loads((Path(args.model_path)/"train_projector.initial.json").read_text())
    if actual_gate!=expected_gate or actual_initial["dataset_samples_sha256"]!=expected_dataset:
        raise RuntimeError("Joint replay Gate initialization or training identities differ")
    if tensor_hash(immutable())!=saved["immutable_sha256"]:
        raise RuntimeError("Joint replay modified public ESM/KG")
    write_json(Path(args.model_path).parent/"joint_replay_checks.json",dict(success=True,
        original_inputs=str(path),same_post_s3_experts=True,same_rng=True,
        same_gate_initialization=True,same_training_dataset=True,public_esm_kg_unchanged=True,
        evaluation="restored validation-best complete S4 checkpoint; refreshed expert validation"))
