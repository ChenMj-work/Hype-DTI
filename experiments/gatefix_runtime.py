"""Use a validation-selected complete S4 state for both gate and expert authorization."""
from pathlib import Path

import torch

from historical_support import capture_rng, restore_rng, restore_compact


def prepare_selected_gate_state(model, valid_loader, test_loader, args):
    if args.historical_variant != "b1" and not args.historical_joint and not getattr(args, "historical_paired_joint", False) and not getattr(args, "bio_budget_protocol", False):
        raise ValueError("Complete-state selection requires an expert-updating branch or the explicit paired evaluation protocol")
    path = Path(args.model_path) / "gate_valid_best_event.pth"
    selected = torch.load(str(path), map_location="cpu")
    # Restore the entire compact Gate state, including both trainable experts.
    # ESM and KG are immutable public inputs excluded by compact_state.
    restore_compact(model, selected["state"])
    rng = capture_rng()
    try:
        model.eval()
        gate_valid = tuple(map(float, model.evaluate(valid_loader, args)))
        expected = tuple(selected["valid"][k] for k in ("acc", "auc", "aupr"))
        if max(abs(a-b) for a, b in zip(gate_valid, expected)) > 1e-6:
            raise RuntimeError("Selected Gate checkpoint validation mismatch: actual={} expected={}".format(gate_valid, expected))
        values = tuple(map(float, model.evaluate_experts(valid_loader, args)))
        experts_valid = {"self": values[:3], "relation": values[3:]}
        # Diagnostic gate test evaluation occurs only after validation selection.
        # The authorization function below uses exclusively refreshed VALID data.
        gate_test = tuple(map(float, model.evaluate(test_loader, args)))
    finally:
        restore_rng(rng)
    model.gatefix_selection = dict(
        protocol="validation_selected_complete_s4_state_v1",
        epoch=int(selected["epoch"]), checkpoint=path.name,
        selection_metric="valid_aupr", tie_break="earliest_strict_maximum",
        gate_valid=dict(zip(("acc", "auc", "aupr"), gate_valid)),
        expert_valid={name: dict(zip(("acc", "auc", "aupr"), values)) for name, values in experts_valid.items()},
        raw_gate_test=dict(zip(("acc", "auc", "aupr"), gate_test)),
        no_test_based_selection=True, expert_scores_refreshed_after_restore=True)
    print("[gatefix] restored epoch={} valid_aupr={:.6f}; fresh self_aupr={:.6f} relation_aupr={:.6f}".format(
        selected["epoch"], gate_valid[2], experts_valid["self"][2], experts_valid["relation"][2]), flush=True)
    return experts_valid, gate_valid, gate_test
