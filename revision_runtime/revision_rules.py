"""Exact validation decision rules extracted from the supplied server source."""
import math

def metric_saturated(aupr, auc, args):
    return aupr >= args.gate_saturation_level and auc >= args.gate_saturation_level

def acc_guard_metric_not_contradicted(candidate, self_auc, self_aupr, rel_auc, rel_aupr):
    if candidate == "self":
        return not (self_auc < rel_auc and self_aupr < rel_aupr)
    return not (rel_auc < self_auc and rel_aupr < self_aupr)

def choose_gate_anchor(expert_valid, args, valid_n=None):
    self_acc, self_auc, self_aupr = expert_valid["self"]
    rel_acc, rel_auc, rel_aupr = expert_valid["relation"]
    decisions = list()

    def adaptive_gap(metric_name, base_gap, self_value, rel_value):
        if not args.gate_anchor_adaptive_gap or not valid_n:
            return base_gap
        pooled = min(max((self_value + rel_value) / 2.0, 1e-6), 1.0 - 1e-6)
        scale = {
            "aupr": args.gate_anchor_aupr_se_scale,
            "auc": args.gate_anchor_auc_se_scale,
            "acc": args.gate_anchor_acc_se_scale,
        }.get(metric_name, args.gate_anchor_gap_se_scale)
        uncertainty_gap = scale * math.sqrt(pooled * (1.0 - pooled) / max(1, valid_n))
        return max(base_gap, uncertainty_gap)

    metric_specs = [
        ("aupr", self_aupr, rel_aupr, args.gate_anchor_aupr_gap),
        ("auc", self_auc, rel_auc, args.gate_anchor_auc_gap),
        ("acc", self_acc, rel_acc, args.gate_anchor_acc_gap),
    ]
    anchor_name = None
    selected_by = None
    for name, self_value, rel_value, gap in metric_specs:
        diff = self_value - rel_value
        used_gap = adaptive_gap(name, gap, self_value, rel_value)
        winner = "tie"
        if diff > used_gap:
            winner = "self"
        elif -diff > used_gap:
            winner = "relation"
        decisions.append({
            "metric": name,
            "self": self_value,
            "relation": rel_value,
            "diff": diff,
            "gap": used_gap,
            "base_gap": gap,
            "winner": winner,
        })
        if anchor_name is None and winner != "tie":
            anchor_name = winner
            selected_by = name

    if anchor_name is None:
        anchor_name = args.gate_anchor_default
        if anchor_name not in ("self", "relation"):
            anchor_name = "self" if self_aupr >= rel_aupr else "relation"
            selected_by = "aupr_tiebreak"
        else:
            selected_by = "default_tiebreak"
    acc_diff = self_acc - rel_acc
    anchor_acc_gap = args.gate_anchor_acc_guard_gap
    anchor_acc_guard_metric_gap = 0.0
    if args.gate_anchor_acc_guard and valid_n:
        anchor_acc_gap = max(
            args.gate_anchor_acc_guard_gap,
            args.gate_anchor_acc_guard_se_scale / math.sqrt(max(1, valid_n)),
        )
        anchor_acc_guard_metric_gap = args.gate_anchor_acc_guard_metric_scale * anchor_acc_gap
        if anchor_name == "self" and acc_diff < -anchor_acc_gap:
            aupr_adv = self_aupr - rel_aupr
            auc_adv = self_auc - rel_auc
            if (
                max(aupr_adv, auc_adv) < anchor_acc_guard_metric_gap and
                acc_guard_metric_not_contradicted("relation", self_auc, self_aupr, rel_auc, rel_aupr)
            ):
                anchor_name = "relation"
                selected_by = "acc_guard"
        elif anchor_name == "relation" and acc_diff > anchor_acc_gap:
            aupr_adv = rel_aupr - self_aupr
            auc_adv = rel_auc - self_auc
            if (
                max(aupr_adv, auc_adv) < anchor_acc_guard_metric_gap and
                acc_guard_metric_not_contradicted("self", self_auc, self_aupr, rel_auc, rel_aupr)
            ):
                anchor_name = "self"
                selected_by = "acc_guard"

    saturation_guard = False
    saturation_acc_gap = args.gate_saturation_acc_gap
    if args.gate_saturation_guard:
        if (
            anchor_name == "self" and
            metric_saturated(self_aupr, self_auc, args) and
            self_acc < rel_acc - saturation_acc_gap
        ):
            anchor_name = "relation"
            selected_by = "saturation_acc_guard"
            saturation_guard = True
        elif (
            anchor_name == "relation" and
            metric_saturated(rel_aupr, rel_auc, args) and
            rel_acc < self_acc - saturation_acc_gap
        ):
            anchor_name = "self"
            selected_by = "saturation_acc_guard"
            saturation_guard = True

    return anchor_name, {
        "selected_by": selected_by,
        "decisions": decisions,
        "valid_n": valid_n,
        "adaptive_gap": args.gate_anchor_adaptive_gap,
        "acc_diff": acc_diff,
        "acc_guard_gap": anchor_acc_gap,
        "acc_guard_metric_gap": anchor_acc_guard_metric_gap,
        "acc_guard_self_metric_ok": acc_guard_metric_not_contradicted("self", self_auc, self_aupr, rel_auc, rel_aupr),
        "acc_guard_relation_metric_ok": acc_guard_metric_not_contradicted("relation", self_auc, self_aupr, rel_auc, rel_aupr),
        "saturation_guard": saturation_guard,
        "saturation_level": args.gate_saturation_level,
        "saturation_acc_gap": saturation_acc_gap,
    }

def choose_gate_fallback_expert(expert_valid, args, valid_n=None):
    self_acc, self_auc, self_aupr = expert_valid["self"]
    rel_acc, rel_auc, rel_aupr = expert_valid["relation"]
    diff = self_aupr - rel_aupr
    base_gap = args.gate_fallback_expert_aupr_gap
    if args.gate_fallback_expert_adaptive_gap and valid_n:
        pooled = min(max((self_aupr + rel_aupr) / 2.0, 1e-6), 1.0 - 1e-6)
        adaptive_gap = args.gate_fallback_expert_se_scale * math.sqrt(
            pooled * (1.0 - pooled) / max(1, valid_n)
        )
        used_gap = max(base_gap, adaptive_gap)
    else:
        used_gap = base_gap
    if diff > used_gap:
        selected = "self"
        selected_by = "aupr"
    elif -diff > used_gap:
        selected = "relation"
        selected_by = "aupr"
    else:
        if diff > 0:
            selected = "self"
            selected_by = "aupr_soft_tiebreak"
        elif diff < 0:
            selected = "relation"
            selected_by = "aupr_soft_tiebreak"
        else:
            selected = args.gate_fallback_expert_default
            selected_by = "default_tiebreak"
    if selected not in ("self", "relation"):
        selected = "self" if self_aupr >= rel_aupr else "relation"
        selected_by = "aupr_tiebreak"
    acc_diff = self_acc - rel_acc
    if args.gate_fallback_expert_acc_guard and valid_n:
        acc_gap = max(
            args.gate_fallback_expert_acc_gap,
            args.gate_fallback_expert_acc_se_scale / math.sqrt(max(1, valid_n)),
        )
        aupr_override_gap = max(
            used_gap,
            args.gate_fallback_expert_acc_guard_aupr_scale * acc_gap,
        )
        allow_acc_tiebreak = abs(diff) <= args.gate_fallback_expert_acc_tiebreak_aupr_tol
        if (
            selected == "self" and
            acc_diff < -acc_gap and
            allow_acc_tiebreak and
            diff < aupr_override_gap and
            acc_guard_metric_not_contradicted("relation", self_auc, self_aupr, rel_auc, rel_aupr)
        ):
            selected = "relation"
            selected_by = "acc_guard"
        elif (
            selected == "relation" and
            acc_diff > acc_gap and
            allow_acc_tiebreak and
            -diff < aupr_override_gap and
            acc_guard_metric_not_contradicted("self", self_auc, self_aupr, rel_auc, rel_aupr)
        ):
            selected = "self"
            selected_by = "acc_guard"
    else:
        acc_gap = args.gate_fallback_expert_acc_gap
        aupr_override_gap = used_gap
        allow_acc_tiebreak = False
    saturation_guard = False
    saturation_acc_gap = args.gate_saturation_acc_gap
    if args.gate_saturation_guard:
        if (
            selected == "self" and
            metric_saturated(self_aupr, self_auc, args) and
            self_acc < rel_acc - saturation_acc_gap
        ):
            selected = "relation"
            selected_by = "saturation_acc_guard"
            saturation_guard = True
        elif (
            selected == "relation" and
            metric_saturated(rel_aupr, rel_auc, args) and
            rel_acc < self_acc - saturation_acc_gap
        ):
            selected = "self"
            selected_by = "saturation_acc_guard"
            saturation_guard = True
    return selected, {
        "selected_by": selected_by,
        "diff": diff,
        "gap": used_gap,
        "acc_diff": acc_diff,
        "acc_gap": acc_gap,
        "acc_guard_aupr_gap": aupr_override_gap,
        "acc_tiebreak_aupr_tol": args.gate_fallback_expert_acc_tiebreak_aupr_tol,
        "acc_tiebreak_allowed": allow_acc_tiebreak,
        "self_aupr": self_aupr,
        "rel_aupr": rel_aupr,
        "self_acc": self_acc,
        "rel_acc": rel_acc,
        "self_metric_ok": acc_guard_metric_not_contradicted("self", self_auc, self_aupr, rel_auc, rel_aupr),
        "relation_metric_ok": acc_guard_metric_not_contradicted("relation", self_auc, self_aupr, rel_auc, rel_aupr),
        "valid_n": valid_n,
        "saturation_guard": saturation_guard,
        "saturation_level": args.gate_saturation_level,
        "saturation_acc_gap": saturation_acc_gap,
    }

def authorize_gate(gate_metrics, expert_valid, args, n):
    valid_labels = range(n)
    gate_expert_valid = expert_valid
    best_gate_valid_acc, best_gate_valid_auc, best_gate_valid_aupr = gate_metrics
    best_expert_name, fallback_expert_stats = choose_gate_fallback_expert(
        gate_expert_valid, args, valid_n=len(valid_labels)
    )
    _, gate_anchor_stats = choose_gate_anchor(gate_expert_valid, args, valid_n=len(valid_labels))
    best_expert_acc, best_expert_auc, best_expert_valid = gate_expert_valid[best_expert_name]
    gate_accept_gain = None
    gate_aupr_gain = best_gate_valid_aupr - best_expert_valid
    gate_auc_gain = best_gate_valid_auc - best_expert_auc
    gate_pareto_ok = False
    if args.gate_accept_delta is not None:
        valid_n_for_accept = max(1, len(valid_labels))
        adaptive_accept_delta = max(
            args.gate_accept_delta,
            args.gate_accept_se_scale / math.sqrt(valid_n_for_accept)
        )
        gate_auc_ok = best_gate_valid_auc >= best_expert_auc - args.gate_auc_tolerance
        gate_acc_guard_gap = max(
            args.gate_accept_acc_guard_gap,
            args.gate_accept_acc_guard_se_scale / math.sqrt(valid_n_for_accept)
        )
        gate_acc_ok = (
            (not args.gate_accept_acc_guard) or
            best_gate_valid_acc >= best_expert_acc - gate_acc_guard_gap
        )
        gate_saturation_accept_ok = True
        gate_saturation_noninferior_ok = False
        gate_saturation_ref = max(
            best_gate_valid_aupr,
            best_gate_valid_auc,
            best_expert_valid,
            best_expert_auc,
        )
        if (
            args.gate_saturation_guard and
            metric_saturated(best_gate_valid_aupr, best_gate_valid_auc, args)
        ):
            gate_saturation_accept_ok = (
                best_gate_valid_acc > best_expert_acc + args.gate_saturation_acc_gap
            )
        if args.gate_accept_saturation_noninferior:
            gate_saturation_noninferior_ok = (
                gate_saturation_ref >= args.gate_accept_saturation_noninferior_level and
                best_gate_valid_aupr >= best_expert_valid - args.gate_accept_saturation_aupr_tolerance and
                best_gate_valid_auc >= best_expert_auc - args.gate_auc_tolerance and
                gate_acc_ok
            )
        pareto_expert_gap_threshold = max(
            args.gate_accept_pareto_min_expert_aupr_gap,
            args.gate_accept_pareto_expert_gap_scale / math.sqrt(valid_n_for_accept)
        )
        gate_pareto_ok = (
            args.gate_accept_pareto_if_noninferior and
            abs(fallback_expert_stats["diff"]) >= pareto_expert_gap_threshold and
            best_gate_valid_aupr >= best_expert_valid - args.gate_accept_pareto_aupr_tolerance and
            gate_auc_ok
        )
        if args.gate_accept_metric == "combined":
            if args.gate_accept_adaptive_weights:
                gate_aupr_ref = min(max((best_gate_valid_aupr + best_expert_valid) / 2.0, 1e-6), 1.0 - 1e-6)
                gate_auc_ref = min(max((best_gate_valid_auc + best_expert_auc) / 2.0, 1e-6), 1.0 - 1e-6)
                aupr_se = math.sqrt(gate_aupr_ref * (1.0 - gate_aupr_ref) / valid_n_for_accept)
                auc_se = math.sqrt(gate_auc_ref * (1.0 - gate_auc_ref) / valid_n_for_accept)
                aupr_w = 1.0 / max(aupr_se, 1e-8)
                auc_w = 1.0 / max(auc_se, 1e-8)
            else:
                aupr_w = args.gate_accept_aupr_weight
                auc_w = args.gate_accept_auc_weight
            weight_sum = max(1e-8, aupr_w + auc_w)
            aupr_w = aupr_w / weight_sum
            auc_w = auc_w / weight_sum
            gate_accept_gain = aupr_w * gate_aupr_gain + auc_w * gate_auc_gain
            gate_aupr_ok = gate_accept_gain >= adaptive_accept_delta
            fallback_rule = "combined_adaptive_accept_delta"
        else:
            gate_accept_gain = gate_aupr_gain
            gate_aupr_ok = best_gate_valid_aupr >= best_expert_valid + adaptive_accept_delta
            fallback_rule = "adaptive_accept_delta"
        use_fallback = not (gate_aupr_ok and gate_auc_ok and gate_acc_ok and gate_saturation_accept_ok)
        if use_fallback and gate_pareto_ok:
            use_fallback = False
            fallback_rule = f"{fallback_rule}+pareto_valid_noninferior"
        if use_fallback and gate_saturation_noninferior_ok:
            use_fallback = False
            fallback_rule = f"{fallback_rule}+saturation_valid_noninferior"
        if not gate_acc_ok:
            use_fallback = True
            fallback_rule = f"{fallback_rule}+acc_guard"
        if not gate_saturation_accept_ok:
            use_fallback = True
            fallback_rule = f"{fallback_rule}+saturation_acc_guard"
    else:
        valid_n_for_accept = max(1, len(valid_labels))
        adaptive_accept_delta = None
        gate_auc_ok = True
        gate_acc_guard_gap = None
        gate_acc_ok = True
        gate_saturation_accept_ok = True
        gate_saturation_noninferior_ok = False
        gate_saturation_ref = None
        gate_aupr_ok = best_gate_valid_aupr + args.gate_fallback_margin >= best_expert_valid
        gate_accept_gain = gate_aupr_gain
        gate_pareto_ok = False
        pareto_expert_gap_threshold = None
        use_fallback = best_gate_valid_aupr + args.gate_fallback_margin < best_expert_valid
        fallback_rule = "fallback_margin"
    return {"predictor": best_expert_name if use_fallback else "gate",
            "fallback_expert": best_expert_name, "rule": fallback_rule}
