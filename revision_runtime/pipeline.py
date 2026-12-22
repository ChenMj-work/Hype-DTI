"""
a forward of model (assuming batch size is 1) can compute the score for a positive triplet, or scores of all related
negative triplets(certainly containing the positive triplet itself)
There is no use of train_neg.txt
derive from my previous file kge_self.py
"""

# !/usr/bin/python3

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import gc
import math

import datetime
import sys

import subprocess

import pickle
import json
import csv

from torch.utils.data import DataLoader


from utils_mine import *
from esm_model import *
from few_dataloader import *
import itertools
import random
import time
from collections import defaultdict
from pathlib import Path
import revision_support as rev
from revision_guard import load_entity_signatures, filter_protected_candidates, audit_training_selection




def main(args, start_time):
    self_init_rng_state = None

    def capture_random_states():
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state().clone(),
            "cuda": [state.clone() for state in torch.cuda.get_rng_state_all()]
                    if torch.cuda.is_available() else None,
        }

    def restore_random_states(state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if state["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])

    def ensure_diag_dir(args):
        diag_dir = os.path.join(args.pkl_path, "diagnostics")
        os.makedirs(diag_dir, exist_ok=True)
        return diag_dir

    def clone_state_dict(model):
        return rev.clone_trainable_state(model)

    def restore_state_dict(model, state):
        device_state = {name: value.to(args.device) for name, value in state.items()}
        rev.restore_state(model, device_state)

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

    def build_gate_local_competence_bank(model, valid_dataloader, args, anchor_prior_is_self):
        feature_chunks = list()
        weak_win_chunks = list()
        anchor_win_chunks = list()
        self_only_total = 0
        rel_only_total = 0
        both_correct_total = 0
        both_wrong_total = 0
        n_total = 0
        model.eval()
        with torch.no_grad():
            for batch in valid_dataloader:
                smiles_feats, seq_feats = batch[0], batch[1]
                labels, heads, tails = batch[2], batch[3], batch[4]
                smiles_feats, seq_feats = model._move_self_inputs(smiles_feats, seq_feats, args.device)
                labels = labels.to(args.device)
                heads = heads.to(args.device)
                tails = tails.to(args.device)
                _, aux = model._forward_with_aux(heads, tails, smiles_feats, seq_feats, None)
                self_correct = aux["res_self"].argmax(1).eq(labels)
                rel_correct = aux["res_relation"].argmax(1).eq(labels)
                if anchor_prior_is_self:
                    weak_win = rel_correct & (~self_correct)
                    anchor_win = self_correct & (~rel_correct)
                else:
                    weak_win = self_correct & (~rel_correct)
                    anchor_win = rel_correct & (~self_correct)
                feature_chunks.append(aux["base_features"].detach().cpu())
                weak_win_chunks.append(weak_win.float().detach().cpu())
                anchor_win_chunks.append(anchor_win.float().detach().cpu())
                self_only_total += int((self_correct & (~rel_correct)).sum().item())
                rel_only_total += int((rel_correct & (~self_correct)).sum().item())
                both_correct_total += int((self_correct & rel_correct).sum().item())
                both_wrong_total += int(((~self_correct) & (~rel_correct)).sum().item())
                n_total += int(labels.numel())
        if not feature_chunks:
            return None, None, None, {"n": 0}
        features = torch.cat(feature_chunks, dim=0)
        weak_win = torch.cat(weak_win_chunks, dim=0)
        anchor_win = torch.cat(anchor_win_chunks, dim=0)
        stats = {
            "n": n_total,
            "weak_win_rate": float(weak_win.mean().item()) if weak_win.numel() else 0.0,
            "anchor_win_rate": float(anchor_win.mean().item()) if anchor_win.numel() else 0.0,
            "self_only": self_only_total,
            "rel_only": rel_only_total,
            "both_correct": both_correct_total,
            "both_wrong": both_wrong_total,
        }
        return features, weak_win, anchor_win, stats

    def compute_binary_metrics(labels, probs, threshold=0.5):
        tp = fp = tn = fn = 0
        for label, prob in zip(labels, probs):
            pred = 1 if prob >= threshold else 0
            if label == 1 and pred == 1:
                tp += 1
            elif label == 0 and pred == 1:
                fp += 1
            elif label == 0 and pred == 0:
                tn += 1
            else:
                fn += 1
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        acc = (tp + tn) / len(labels) if labels else 0.0
        return {
            "threshold": threshold,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
            "acc": acc,
        }

    def triples_to_names(triples, id2entity, id2relation):
        return [(id2entity[h], id2relation[r], id2entity[t]) for h, r, t in triples]

    def write_json(obj, filepath):
        with open(filepath, "w", encoding="utf-8") as fout:
            json.dump(obj, fout, indent=2)

    def save_prediction_diagnostics(stage, split, model, dataloader, triples, labels, args, id2entity, id2relation):
        probs = model.evaluate(dataloader, args, if_metric=False)
        labels = labels.tolist() if hasattr(labels, "tolist") else list(labels)
        diag_dir = ensure_diag_dir(args)
        prefix = f"{start_time}__{stage}__{split}"
        csv_path = os.path.join(diag_dir, f"{prefix}.csv")
        named_triples = triples_to_names(triples, id2entity, id2relation)
        with open(csv_path, "w", newline="", encoding="utf-8") as fout:
            writer = csv.writer(fout)
            writer.writerow(["idx", "head_id", "relation_id", "tail_id", "head", "relation", "tail", "label", "prob_pos"])
            for idx, ((h, r, t), (head, rel, tail), label, prob) in enumerate(zip(triples, named_triples, labels, probs)):
                writer.writerow([idx, h, r, t, head, rel, tail, label, prob])

        summary = {
            "stage": stage,
            "split": split,
            "dataset": args.dataset,
            "num_samples": len(labels),
            "num_pos": int(sum(labels)),
            "num_neg": int(len(labels) - sum(labels)),
            "mean_prob_pos": float(np.mean(probs)) if probs else 0.0,
            "mean_prob_true_pos": float(np.mean([p for p, y in zip(probs, labels) if y == 1])) if any(y == 1 for y in labels) else 0.0,
            "mean_prob_true_neg": float(np.mean([p for p, y in zip(probs, labels) if y == 0])) if any(y == 0 for y in labels) else 0.0,
            "confusion_0_5": compute_binary_metrics(labels, probs, 0.5),
        }
        if len(set(labels)) > 1:
            summary["auc"] = float(roc_auc_score(labels, probs))
            summary["aupr"] = float(average_precision_score(labels, probs))
        json_path = os.path.join(diag_dir, f"{prefix}.summary.json")
        write_json(summary, json_path)
        print(f"[diagnostics] {stage} {split}: AUC={summary.get('auc', 0):.4f}, AUPR={summary.get('aupr', 0):.4f}, "
              f"FP={summary['confusion_0_5']['fp']}, FN={summary['confusion_0_5']['fn']}")
        print(f"[diagnostics] saved {csv_path}")
        print(f"[diagnostics] saved {json_path}")
        return summary

    def save_pseudo_label_diagnostics(stage, triple_preds, selected_pos, selected_neg, args, id2entity, id2relation):
        diag_dir = ensure_diag_dir(args)
        prefix = f"{start_time}__{stage}"
        summary = {
            "stage": stage,
            "dataset": args.dataset,
            "candidate_count": len(triple_preds) if triple_preds else 0,
            "selected_pos_count": len(selected_pos),
            "selected_neg_count": len(selected_neg),
            "selected_pos_score_min": float(min([s for _, s in selected_pos])) if selected_pos else None,
            "selected_pos_score_max": float(max([s for _, s in selected_pos])) if selected_pos else None,
            "selected_pos_score_mean": float(np.mean([s for _, s in selected_pos])) if selected_pos else None,
            "selected_neg_score_min": float(min([s for _, s in selected_neg])) if selected_neg else None,
            "selected_neg_score_max": float(max([s for _, s in selected_neg])) if selected_neg else None,
            "selected_neg_score_mean": float(np.mean([s for _, s in selected_neg])) if selected_neg else None,
        }
        summary_path = os.path.join(diag_dir, f"{prefix}.pseudo.summary.json")
        write_json(summary, summary_path)
        csv_path = os.path.join(diag_dir, f"{prefix}.pseudo.selected.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as fout:
            writer = csv.writer(fout)
            writer.writerow(["kind", "rank", "head_id", "relation_id", "tail_id", "head", "relation", "tail", "score"])
            for kind, samples in (("pos", selected_pos), ("neg", selected_neg)):
                for rank, ((h, r, t), score) in enumerate(samples):
                    head, rel, tail = triples_to_names([(h, r, t)], id2entity, id2relation)[0]
                    writer.writerow([kind, rank, h, r, t, head, rel, tail, score])
        print(f"[diagnostics] pseudo labels saved {csv_path}")

    def pick_with_diversity(candidates, count, head_limit, tail_limit, used_triples=None, head_counts=None, tail_counts=None):
        if count <= 0:
            return []
        picked = []
        if used_triples is None:
            used_triples = set()
        if head_counts is None:
            head_counts = defaultdict(int)
        if tail_counts is None:
            tail_counts = defaultdict(int)
        for item in candidates:
            tri = item[0]
            head, _, tail = tri
            if tri in used_triples:
                continue
            if head_counts[head] >= head_limit or tail_counts[tail] >= tail_limit:
                continue
            picked.append(item)
            used_triples.add(tri)
            head_counts[head] += 1
            tail_counts[tail] += 1
            if len(picked) >= count:
                break
        if len(picked) < count:
            for item in candidates:
                tri = item[0]
                if tri in used_triples:
                    continue
                picked.append(item)
                used_triples.add(tri)
                if len(picked) >= count:
                    break
        return picked

    def select_reliable_relation_to_self(triple_preds, pos_count, neg_count, args):
        if args.revision_variant == 'no_forward_filter':
            return rev.unfiltered_forward(triple_preds, pos_count, neg_count, args.seed)
        head_limit = args.pseudo_head_limit
        tail_limit = args.pseudo_tail_limit
        pos_candidates = [(tri, score, score) for tri, score in triple_preds if score >= args.r2s_pos_threshold]
        neg_candidates = [(tri, score, 1 - score) for tri, score in reversed(triple_preds) if score <= args.r2s_neg_threshold]
        if len(pos_candidates) < pos_count:
            pos_candidates = [(tri, score, score) for tri, score in triple_preds]
        if len(neg_candidates) < neg_count:
            neg_candidates = [(tri, score, 1 - score) for tri, score in reversed(triple_preds)]
        selected_pos = pick_with_diversity(pos_candidates, pos_count, head_limit, tail_limit)
        selected_neg = pick_with_diversity(neg_candidates, neg_count, head_limit, tail_limit)
        print(f"[pseudo] relation->self reliable selection: pos={len(selected_pos)}/{pos_count}, neg={len(selected_neg)}/{neg_count}, "
              f"pos_threshold={args.r2s_pos_threshold}, neg_threshold={args.r2s_neg_threshold}")
        return [(tri, score) for tri, score, _ in selected_pos], [(tri, score) for tri, score, _ in selected_neg]

    def score_triples_with_relation_model(rel_model, triples, args, ent_id2smiles, ent_id2seq):
        dataloader = DataLoader(RelationScoreDataset(triples),
                                batch_size=args.test_batch_size,
                                shuffle=False,
                                num_workers=max(1, args.cpu_num // 100),
                                collate_fn=RelationScoreDataset.collate_fn)
        return rel_model.evaluate(dataloader, args, if_metric=False)

    def select_hybrid_self_to_relation(triple_preds, rel_model, pos_count, neg_count, args, ent_id2smiles, ent_id2seq):
        triples = [tri for tri, _ in triple_preds]
        relation_scores = score_triples_with_relation_model(rel_model, triples, args, ent_id2smiles, ent_id2seq)
        items = [(tri, self_score, rel_score) for (tri, self_score), rel_score in zip(triple_preds, relation_scores)]

        agree_pos_count = int(round(pos_count * args.hybrid_agreement_ratio))
        explore_pos_count = pos_count - agree_pos_count
        agree_neg_count = int(round(neg_count * args.hybrid_agreement_ratio))
        explore_neg_count = neg_count - agree_neg_count

        head_limit = args.pseudo_head_limit
        tail_limit = args.pseudo_tail_limit
        agree_pos = sorted(((tri, ss, ss * rs) for tri, ss, rs in items), key=lambda x: x[2], reverse=True)
        explore_pos = sorted(((tri, ss, ss * (1 - rs)) for tri, ss, rs in items), key=lambda x: x[2], reverse=True)
        agree_neg = sorted(((tri, ss, (1 - ss) * (1 - rs)) for tri, ss, rs in items), key=lambda x: x[2], reverse=True)
        explore_neg = sorted(((tri, ss, (1 - ss) * rs) for tri, ss, rs in items), key=lambda x: x[2], reverse=True)

        used_pos = set()
        pos_head_counts = defaultdict(int)
        pos_tail_counts = defaultdict(int)
        selected_agree_pos = pick_with_diversity(agree_pos, agree_pos_count, head_limit, tail_limit,
                                                 used_pos, pos_head_counts, pos_tail_counts)
        selected_explore_pos = pick_with_diversity(explore_pos, explore_pos_count, head_limit, tail_limit,
                                                   used_pos, pos_head_counts, pos_tail_counts)

        used_neg = set()
        neg_head_counts = defaultdict(int)
        neg_tail_counts = defaultdict(int)
        selected_agree_neg = pick_with_diversity(agree_neg, agree_neg_count, head_limit, tail_limit,
                                                 used_neg, neg_head_counts, neg_tail_counts)
        selected_explore_neg = pick_with_diversity(explore_neg, explore_neg_count, head_limit, tail_limit,
                                                   used_neg, neg_head_counts, neg_tail_counts)

        selected_pos = [(tri, ss) for tri, ss, _ in selected_agree_pos + selected_explore_pos]
        selected_neg = [(tri, ss) for tri, ss, _ in selected_agree_neg + selected_explore_neg]
        pos_weights = [args.agreement_pseudo_weight] * len(selected_agree_pos) + [args.exploration_pseudo_weight] * len(selected_explore_pos)
        neg_weights = [args.agreement_pseudo_weight] * len(selected_agree_neg) + [args.exploration_pseudo_weight] * len(selected_explore_neg)
        print(f"[pseudo] self->relation hybrid selection: pos agreement/explore={len(selected_agree_pos)}/{len(selected_explore_pos)}, "
              f"neg agreement/explore={len(selected_agree_neg)}/{len(selected_explore_neg)}, ratio={args.hybrid_agreement_ratio}")
        return selected_pos, selected_neg, pos_weights, neg_weights

    def select_distill_self_to_relation(triple_preds, rel_model, args, ent_id2smiles, ent_id2seq):
        triples = [tri for tri, _ in triple_preds]
        relation_scores = score_triples_with_relation_model(rel_model, triples, args, ent_id2smiles, ent_id2seq)
        items = [(tri, float(self_score), float(rel_score))
                 for (tri, self_score), rel_score in zip(triple_preds, relation_scores)]

        pos_count = max(0, int(len(triple_preds) * args.s2r_distill_pos_ratio))
        neg_count = max(0, int(len(triple_preds) * args.s2r_distill_neg_ratio))
        agree_count = max(0, int(len(triple_preds) * args.s2r_distill_agreement_ratio))
        head_limit = args.pseudo_head_limit
        tail_limit = args.pseudo_tail_limit

        useful_pos = sorted(
            ((tri, ss, ss * (1.0 - abs(rs - 0.5) * 2.0)) for tri, ss, rs in items
             if ss >= args.s2r_distill_pos_threshold and abs(rs - 0.5) <= args.s2r_relation_uncertain_width),
            key=lambda x: x[2], reverse=True)
        useful_neg = sorted(
            ((tri, ss, (1.0 - ss) * (1.0 - abs(rs - 0.5) * 2.0)) for tri, ss, rs in items
             if ss <= args.s2r_distill_neg_threshold and abs(rs - 0.5) <= args.s2r_relation_uncertain_width),
            key=lambda x: x[2], reverse=True)
        agree = sorted(
            ((tri, ss, max(ss * rs, (1.0 - ss) * (1.0 - rs))) for tri, ss, rs in items
             if (ss >= args.s2r_distill_pos_threshold and rs >= args.s2r_distill_pos_threshold) or
                (ss <= args.s2r_distill_neg_threshold and rs <= args.s2r_distill_neg_threshold)),
            key=lambda x: x[2], reverse=True)

        soft_head_counts = defaultdict(int)
        soft_tail_counts = defaultdict(int)
        soft_used = set()
        selected_pos = pick_with_diversity(useful_pos, pos_count, head_limit, tail_limit,
                                           soft_used, soft_head_counts, soft_tail_counts)
        selected_neg = pick_with_diversity(useful_neg, neg_count, head_limit, tail_limit,
                                           soft_used, soft_head_counts, soft_tail_counts)
        selected_agree = pick_with_diversity(agree, agree_count, head_limit, tail_limit,
                                             soft_used, soft_head_counts, soft_tail_counts)
        selected_soft = selected_pos + selected_neg + selected_agree

        pos_preview = [(tri, ss) for tri, ss, _ in selected_pos + selected_agree if ss >= 0.5]
        neg_preview = [(tri, ss) for tri, ss, _ in selected_neg + selected_agree if ss < 0.5]
        print(f"[distill] self->relation selected: useful_pos={len(selected_pos)}/{pos_count}, "
              f"useful_neg={len(selected_neg)}/{neg_count}, agreement={len(selected_agree)}/{agree_count}, "
              f"soft_weight={args.s2r_distill_weight}")
        return [(tri, -1, ss) for tri, ss, _ in selected_soft], pos_preview, neg_preview
    def auto_select_device(use_gpu, gpu_id, remap, required_mem_min=2000, strategy='random'):
        """
        Auto select GPU device
        memory_max: gpu whose used memory exceeding memory_max will no be random selected
        required_mem_min: min required memory of the program
        """

        def get_gpu_memory_map(remap):
            """Get the current gpu usage."""
            result = subprocess.check_output(
                [
                    'nvidia-smi', '--query-gpu=memory.used',
                    '--format=csv,nounits,noheader'
                ], encoding='utf-8')
            gpu_memory = np.array([int(x) for x in result.strip().split('\n')])
            # nvidia GPU id needs to be remapped to align with the cuda id
            # remap = [2, 3, 7, 8, 0, 1, 4, 5, 6, 9]
            return gpu_memory[remap]

        def get_total_gpu_memory_map(remap):
            """Get the total gpu memory."""
            result = subprocess.check_output(
                [
                    'nvidia-smi', '--query-gpu=memory.total',
                    '--format=csv,nounits,noheader'
                ], encoding='utf-8')
            gpu_memory = np.array([int(x) for x in result.strip().split('\n')])
            # nvidia GPU id needs to be remapped to align with the cuda id
            # remap = [2, 3, 7, 8, 0, 1, 4, 5, 6, 9]
            return gpu_memory[remap]

        if torch.cuda.is_available() and use_gpu:
            if gpu_id == -1:
                total_memory_raw = get_total_gpu_memory_map(remap)
                memory_raw = get_gpu_memory_map(remap)
                available_memory = total_memory_raw - memory_raw
                available_memory[0] = available_memory[0] - 24000  # the first gpu is not suggested to use
                # set cuda ids which are not available
                unavailable_gpu = []
                for i, m in enumerate(available_memory):
                    if m < required_mem_min:
                        unavailable_gpu.append(i)
                print('Total GPU Mem: {}'.format(total_memory_raw))
                print('Available GPU Mem: {}'.format(available_memory))
                print('Unselectable GPU ID: {}'.format(unavailable_gpu))
                if strategy == 'random':
                    memory = available_memory / available_memory.sum()
                    memory[unavailable_gpu] = 0
                    gpu_prob = memory / memory.sum()
                    cuda = np.random.choice(len(gpu_prob), p=gpu_prob)
                    print('GPU Prob: {}'.format(gpu_prob.round(2)))
                    print(
                        'Random select GPU, select GPU {} with mem: {}'.format(
                            cuda, available_memory[cuda]))
                elif strategy == "max":
                    available_memory[unavailable_gpu] = 0
                    cuda = np.argmax(available_memory)
                    print(
                        'Max select GPU, select GPU {} with mem: {}'.format(
                            cuda, available_memory[cuda]))
                else:
                    raise AssertionError
                return torch.device('cuda:{}'.format(cuda))
            elif 0 <= gpu_id <= 9:
                print(
                    'Manually select GPU, select GPU {}'.format(
                        gpu_id))
                return torch.device('cuda:{}'.format(gpu_id))
            else:
                raise ValueError("The GPU id is invalid！")
        else:
            print('cuda not available')
            return torch.device("cpu")

    class EarlyStopping:
        """Early stops the training if validation loss doesn't improve after a given patience."""

        def __init__(self, directory, save, save_thre, save_mul, fun, patience=15,
                     ):
            """

            """
            self.patience = patience  #15
            self.counter = 0
            self.best_score = float('-inf')
            self.early_stop = False
            self.directory = directory
            self.best_model_path = None
            self.trace_fun = print
            self.save = save
            self.save_thre = save_thre
            self.save_mul = save_mul
            self.fun = fun

        def __call__(self, score, model):
            if (1 - score) >= (1 - self.best_score) * 0.97:
                if_opt = False
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
                    self.trace_fun("Training early stopped!")
            else:
                if_opt = True
                self.best_score = score
                self.counter = 0
                self.trace_fun("*****************new opt*******************")
                if self.save and score>self.save_thre:
                    if self.save_mul:
                        save2file(model, self.directory, start_time, info=self.fun + "_" + str(score))
                    else:
                        save2file(model, self.directory, start_time, info=self.fun)
                    self.trace_fun("model saved")


            return self.early_stop, if_opt



    def train_loop(kge_model, optimizer, warm_up_steps, train_iterator, train_step_fun, if_valid=False,
                   valid_dataloader=None, valid_labels=None, test_loop=None, test_module_name=None, test_dataloader=None, test_labels=None):
        #  valid_step save_thre patience
        current_learning_rate = args.learning_rate
        opt_aupr = float("-inf")
        early_stop_count = 0
        model_path = str()
        try:
            for step in range(args.max_relation_steps):  # TODO
                # loss = train_step_fun(kge_model, optimizer, train_iterator, args)
                # if step >= warm_up_steps:
                #     current_learning_rate = current_learning_rate / 10
                #     optimizer = torch.optim.Adam(
                #         filter(lambda p: p.requires_grad, kge_model.parameters()),
                #         lr=current_learning_rate,
                #         weight_decay=args.weight_decay
                #     )
                #     warm_up_steps = warm_up_steps * 3

                if if_valid:  # save according to valid
                    # if (step + 1) % (args.relation_valid_steps // 8) == 0:
                    #     current_time = str(datetime.datetime.now())[0:-4].replace(' ', '_').replace(":", "_")
                    #
                    #     print(f"{current_time} Loss of step {step}: {loss:.8f}")
                    # if (step + 1) % valid_steps == 0:   # compare test performance of the whole test set every a number of steps.
                    if (step + 1) % (args.relation_valid_steps // 1) == 0: # // 8
                        if test_module_name == "relation":
                            _, acc, auc, aupr = test_loop(args, kge_model, valid_dataloader,
                                                          valid_labels)
                        else:
                            raise ValueError


                        print(f"ACC: {acc:.5f}  AUC: {auc:.5f}  AUPR: {aupr:.5f}")

                        if (1 - aupr) < (1 - opt_aupr) * 0.97:
                            opt_aupr = aupr
                            early_stop_count = 0
                            print("***************new opt***************")
                            if 0 < aupr and args.save:  # TODO
                                save2file(kge_model, f"{args.model_path}/", start_time, info="kge")
                                print("Model saved!")
                            _, test_acc, test_auc, test_aupr = test_loop(args, kge_model, test_dataloader,
                                                                         test_labels)
                            print(f"test ACC: {test_acc:.5f} test AUC: {test_auc:.5f}  AUPR: {test_aupr:.5f}#")

                        else:
                            early_stop_count += 1
                            if early_stop_count >= 2:  # 8 6 30 3000
                                print("Early stopped!")
                                return kge_model, test_acc, test_auc, test_aupr



        except KeyboardInterrupt:
            pass



    def load_model_to_device(model_path, device, load_kge_model=None, load_self_model=None, load_rel_model=None, esm_model=None):
        print("load model from disk...")

        if load_kge_model:
            kwargs, state = torch.load(args.revision_kge_path, map_location=torch.device(f"{device}"))
            model = KGEModel(**kwargs)
        elif load_self_model:
            kwargs, state = torch.load(f"{model_path}/{load_self_model}", map_location=torch.device(f"{device}"))
            if kwargs.get("self_encoder") == "pretrained_embed":
                model = SelfEmbedModel(
                    kwargs["hidden_dim"],
                    kwargs["drug_embed_dim"],
                    kwargs["protein_embed_dim"],
                    kwargs.get("self_embed_dropout", 0.2),
                )
            elif kwargs.get("self_encoder") == "hybrid_embed":
                model = HybridSelfModel(
                    kwargs["hidden_dim"],
                    esm_model,
                    kwargs["drug_embed_dim"],
                    kwargs["protein_embed_dim"],
                    kwargs.get("self_embed_dropout", 0.2),
                )
            else:
                model = SelfModel(kwargs["hidden_dim"], esm_model)
        elif load_rel_model:
            kwargs, state = torch.load(f"{model_path}/{load_rel_model}", map_location=torch.device(f"{device}"))
            model = RelationModel(entity_dim=kwargs["entity_dim"], entity_embeddings=state["entity_embeddings"])
        else:
            raise ValueError

        model.load_state_dict(state, strict=False)
        return model.to(device)

    def load_pretrained_self_embeddings(args):
        drug_path = args.self_drug_embed_path
        protein_path = args.self_protein_embed_path
        if not drug_path:
            drug_path = os.path.join(args.data_path, "../pretrained_self_drug_embed.pt")
        if not protein_path:
            protein_path = os.path.join(args.data_path, "../pretrained_self_protein_embed.pt")
        drug_path = os.path.normpath(drug_path)
        protein_path = os.path.normpath(protein_path)
        drug_raw = torch.load(drug_path, map_location="cpu")
        protein_raw = torch.load(protein_path, map_location="cpu")

        def normalize(raw):
            if isinstance(raw, dict) and "embeddings" in raw:
                raw = raw["embeddings"]
            return {int(k): torch.as_tensor(v, dtype=torch.float32) for k, v in raw.items()}

        drug_embeds = normalize(drug_raw)
        protein_embeds = normalize(protein_raw)
        drug_dim = next(iter(drug_embeds.values())).numel()
        protein_dim = next(iter(protein_embeds.values())).numel()
        print(f"[self-embed] loaded drug embeddings {len(drug_embeds)} from {drug_path}, dim={drug_dim}")
        print(f"[self-embed] loaded protein embeddings {len(protein_embeds)} from {protein_path}, dim={protein_dim}")
        return drug_embeds, protein_embeds, drug_dim, protein_dim

    class RelationScoreDataset(torch.utils.data.Dataset):
        def __init__(self, pos_triples, neg_triples=None, sample_weights=None):
            if neg_triples is None:
                neg_triples = list()
            self.samples = list()
            total_len = len(pos_triples) + len(neg_triples)
            if sample_weights is None:
                sample_weights = [1.0] * total_len
            if len(sample_weights) != total_len:
                raise ValueError("sample_weights length must match pos_triples + neg_triples")
            for i, tri in enumerate(pos_triples + neg_triples):
                label = 1 if i < len(pos_triples) else 0
                self.samples.append((tri, label, sample_weights[i]))

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            tri, label, weight = self.samples[idx]
            head, _, tail = tri
            return 0, 0, label, head, tail, weight

        @staticmethod
        def collate_fn(batch):
            labels = torch.tensor([_[2] for _ in batch])
            heads = torch.tensor([_[3] for _ in batch])
            tails = torch.tensor([_[4] for _ in batch])
            weights = torch.tensor([_[5] for _ in batch], dtype=torch.float32)
            return None, None, labels, heads, tails, weights









    def train_kge(args):

        # if args.warm_up_steps:
        #     warm_up_steps = args.warm_up_steps
        # else:
        #     warm_up_steps = args.max_relation_steps // 2

        warm_up_steps = args.warm_up_steps


        if args.baseline:
            kg_triples = read_triple(os.path.join(f"{args.data_path}/../", 'drkg.tsv'), entity2id,
                                        relation2id)
            train_triples = read_triple(os.path.join(args.data_path, 'train.tsv'), entity2id,
                                        relation2id)
            aug_times = len(kg_triples) // len(train_triples)
            train_triples = train_triples * aug_times + kg_triples
        else:
            train_triples = read_triple(os.path.join(f"{args.data_path}/../", 'drkg.tsv'), entity2id,
                                        relation2id)
        valid_triples = read_triple(os.path.join(args.data_path, 'valid.tsv'), entity2id, relation2id)
        test_triples = read_triple(os.path.join(args.data_path, 'test.tsv'), entity2id, relation2id)
        test_neg_triples = read_triple(os.path.join(args.data_path, 'test_neg.tsv'), entity2id, relation2id)
        valid_neg_triples = read_triple(os.path.join(args.data_path, 'valid_neg.tsv'), entity2id, relation2id)

        valid_labels = torch.cat((torch.ones(len(valid_triples)), torch.zeros(len(valid_neg_triples))))
        test_labels = torch.cat(
            (torch.ones(len(test_triples)), torch.zeros(len(test_neg_triples))))  # do not need it in train

        train_relation_dataloader_head = DataLoader(
            RelationPretrainDataset(train_triples, n_entity, n_relation, args.negative_sample_size, 'head-batch'),
            batch_size=args.relation_batch_size,
            shuffle=True,
            num_workers=max(1, args.cpu_num // 20),
            collate_fn=RelationPretrainDataset.collate_fn,
        )
        train_relation_dataloader_tail = DataLoader(
            RelationPretrainDataset(train_triples, n_entity, n_relation, args.negative_sample_size, 'tail-batch'),
            batch_size=args.relation_batch_size,
            shuffle=True,
            num_workers=max(1, args.cpu_num // 20),
            collate_fn=RelationPretrainDataset.collate_fn
        )
        train_relation_iterator = BidirectionalOneShotIterator(train_relation_dataloader_head,
                                                               train_relation_dataloader_tail)
        test_relation_dataloader = DataLoader(
            TestRelationPretrainDataset(
                test_triples + test_neg_triples,
            ),
            batch_size=args.test_batch_size,
            num_workers=max(1, args.cpu_num // 20),
            collate_fn=TestRelationPretrainDataset.collate_fn,
            shuffle=False
        )
        valid_relation_dataloader = DataLoader(
            TestRelationPretrainDataset(
                valid_triples + valid_neg_triples,
            ),
            batch_size=args.test_batch_size,
            num_workers=max(1, args.cpu_num // 20),
            collate_fn=TestRelationPretrainDataset.collate_fn,
            shuffle=False
        )

        kge_model = KGEModel(
            model_name=args.model,
            nentity=n_entity,
            nrelation=n_relation,
            hidden_dim=args.hidden_dim,
            gamma=args.gamma,
            double_entity_embedding=args.double_entity_embedding,
            double_relation_embedding=args.double_relation_embedding
        )
        kge_model = kge_model.to(args.device)

        # Set training configuration
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, kge_model.parameters()),
            lr=args.learning_rate,
            weight_decay=args.weight_decay
        )



        kge_model, test_acc, test_auc, test_aupr = train_loop(kge_model, optimizer, warm_up_steps, train_relation_iterator, kge_model.train_relation_step,
                   True,
                   valid_relation_dataloader, valid_labels, kge_model.evaluate, "relation", test_relation_dataloader, test_labels)

        return kge_model, test_acc, test_auc, test_aupr


    def gen_psd_label(fun, args, model=None):

        def gen_cartesian_triples(relation2id, ent_id2seq, ent_id2smiles, cartesian_ratio):
            return rev.sample_cartesian(ent_id2smiles, ent_id2seq, relation2id["DTI"],
                                        cartesian_ratio, args.seed, fun, args.revision_candidate_cap)

        if fun == "psd_label_kge":
            psd_ent_id2smiles = ent_id2smiles
            psd_ent_id2seq = ent_id2seq
            psd_dataset_cls = SelfDataset
        elif args.self_encoder == "pretrained_embed":
            psd_ent_id2smiles, psd_ent_id2seq, _, _ = load_pretrained_self_embeddings(args)
            psd_dataset_cls = SelfEmbeddingDataset
        elif args.self_encoder == "hybrid_embed":
            psd_self_ent_id2smiles, psd_self_ent_id2seq, _, _ = load_pretrained_self_embeddings(args)
            psd_ent_id2smiles = {ent_id: feat for ent_id, feat in ent_id2smiles.items()
                                 if ent_id in psd_self_ent_id2smiles}
            psd_ent_id2seq = {ent_id: feat for ent_id, feat in ent_id2seq.items()
                              if ent_id in psd_self_ent_id2seq}
            psd_self_ent_id2smiles = {ent_id: psd_self_ent_id2smiles[ent_id]
                                      for ent_id in psd_ent_id2smiles}
            psd_self_ent_id2seq = {ent_id: psd_self_ent_id2seq[ent_id]
                                   for ent_id in psd_ent_id2seq}
            psd_dataset_cls = HybridSelfDataset
            print(f"[hybrid-self] pseudo candidates use feature intersection: "
                  f"drugs={len(psd_ent_id2smiles)}, proteins={len(psd_ent_id2seq)}")
        else:
            _, esm_alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
            del _
            esm_converter = esm_alphabet.get_batch_converter()
            psd_ent_id2seq, psd_ent_id2smiles = prepare_self_esm_data(f"{args.data_path}/../ent_id2seq.csv",
                                                                      f"{args.data_path}/../ent_id2smiles.csv", esm_converter)
            psd_dataset_cls = SelfDataset

        cartesian_ratio = args.kge_cartesian_ratio if fun == "psd_label_kge" else args.self_cartesian_ratio
        cartesian_triples = gen_cartesian_triples(relation2id, psd_ent_id2seq, psd_ent_id2smiles, cartesian_ratio)
        cartesian_triples, filter_stats, removed = filter_protected_candidates(
            cartesian_triples, args.dataset, *protected_split_lists, id2entity,
            identity_drugs, identity_targets, source=fun)
        candidate_removed[fun] = removed
        print("[revision-guard] candidate filter", fun, filter_stats)


        if psd_dataset_cls is HybridSelfDataset:
            psd_dataset = psd_dataset_cls(cartesian_triples, list(), psd_ent_id2smiles, psd_ent_id2seq,
                                          psd_self_ent_id2smiles, psd_self_ent_id2seq)
        else:
            psd_dataset = psd_dataset_cls(cartesian_triples, list(), psd_ent_id2smiles, psd_ent_id2seq)

        test_cartesian_dataloader = DataLoader(
            psd_dataset,
            batch_size=args.test_batch_size,
            shuffle=False,
            num_workers=max(1, args.cpu_num // 100),
            collate_fn=psd_dataset_cls.collate_fn,
        )
        preds = model.evaluate(test_cartesian_dataloader, args, if_metric=False)

        print("End evaluate~~~~~~~~~~~")
        triple_preds = [(cartesian_triples[i], preds[i]) for i in range(len(preds))]
        triple_preds.sort(key=lambda x: x[1], reverse=True)
        if args.save:
            save2file(triple_preds, args.pkl_path, start_time, info=fun)
        return triple_preds



    def train_module(fun, args, triple_preds=None, kge_model=None, self_model=None, rel_model=None, max_ephs=999999):
        nonlocal self_init_rng_state
        rev.seed_stage(args.seed, fun + ':selection')

        def read_psd_triples(true_triple_len, psd_use_ratio, balance_psd, triple_preds, balance_ratio):
            psd_use_num = int(len(triple_preds) * psd_use_ratio)
            selected_pos = list(triple_preds[i] for i in range(psd_use_num))
            psd_triples = list(tri_pred[0] for tri_pred in selected_pos)
            if balance_psd:
                balance_times = psd_use_num / true_triple_len
                if balance_times < 1:
                    balance_times = 1
                    print("psd triples are fewer than real triples")
                else:
                    balance_times = int(balance_times*balance_ratio)
            else:
                balance_times = 1
            selected_neg = list(random.sample(triple_preds[int(-0.5 * len(triple_preds)):],
                                              psd_use_num + (balance_times - 1) * true_triple_len))
            psd_neg_triples = list(tri_pred[0] for tri_pred in selected_neg)
            return psd_triples, psd_neg_triples, balance_times, selected_pos, selected_neg



        train_real_triples = read_triple(os.path.join(args.data_path, 'train.tsv'), entity2id,
                                         relation2id)
        train_real_neg_triples = read_triple(os.path.join(args.data_path, 'train_neg.tsv'), entity2id,
                                             relation2id)
        train_weights = None
        distill_samples = None

        if fun in ("train_self", "train_relation"):



            if args.use_reliable_pseudo and fun == "train_self":
                psd_use_num = int(len(triple_preds) * args.rel_psd_use_ratio)
                selected_pos, selected_neg = select_reliable_relation_to_self(triple_preds, psd_use_num, psd_use_num, args)
                psd_triples = [tri for tri, _ in selected_pos]
                psd_neg_triples = [tri for tri, _ in selected_neg]
                balance_times = max(1, int((psd_use_num / len(train_real_triples)) * args.rel_balance_ratio)) if args.balance_psd else 1
                train_weights = (
                    [args.real_sample_weight] * (len(train_real_triples) * balance_times) +
                    [args.r2s_pseudo_weight] * len(psd_triples) +
                    [args.real_sample_weight] * len(train_real_neg_triples) +
                    [args.r2s_pseudo_weight] * len(psd_neg_triples)
                )
            elif args.s2r_distill and fun == "train_relation" and rel_model is not None:
                selected_distill, selected_pos, selected_neg = select_distill_self_to_relation(
                    triple_preds, rel_model, args, ent_id2smiles, ent_id2seq)
                distill_samples = selected_distill
                psd_triples = list()
                psd_neg_triples = list()
                balance_times = 1
                train_weights = (
                    [args.real_sample_weight] * len(train_real_triples) +
                    [score for _, _, score in selected_distill] +
                    [args.real_sample_weight] * len(train_real_neg_triples)
                )
            elif args.use_reliable_pseudo and fun == "train_relation" and rel_model is not None:
                psd_use_num = int(len(triple_preds) * args.self_psd_use_ratio)
                neg_use_num = psd_use_num
                if args.balance_psd:
                    balance_times_tmp = psd_use_num / len(train_real_triples)
                    if balance_times_tmp < 1:
                        balance_times_tmp = 1
                    else:
                        balance_times_tmp = int(balance_times_tmp * args.self_balance_ratio)
                    neg_use_num = psd_use_num + (balance_times_tmp - 1) * len(train_real_triples)
                selected_pos, selected_neg, pos_weights, neg_weights = select_hybrid_self_to_relation(
                    triple_preds, rel_model, psd_use_num, neg_use_num, args, ent_id2smiles, ent_id2seq)
                psd_triples = [tri for tri, _ in selected_pos]
                psd_neg_triples = [tri for tri, _ in selected_neg]
                balance_times = max(1, int((psd_use_num / len(train_real_triples)) * args.self_balance_ratio)) if args.balance_psd else 1
                train_weights = (
                    [args.real_sample_weight] * (len(train_real_triples) * balance_times) +
                    pos_weights +
                    [args.real_sample_weight] * len(train_real_neg_triples) +
                    neg_weights
                )
            else:
                psd_triples, psd_neg_triples, balance_times, selected_pos, selected_neg = read_psd_triples(len(train_real_triples),
                                                                               args.self_psd_use_ratio if fun=="train_relation" else args.rel_psd_use_ratio,
                                                                               args.balance_psd,
                                                                               triple_preds,
                                                                               args.self_balance_ratio if fun == "train_relation" else args.rel_balance_ratio
                                                                               )
            should_save_module_diag = args.save_diagnostics and (args.diagnostics_all_modules or fun == "train_relation")
            if should_save_module_diag:
                save_pseudo_label_diagnostics(fun, triple_preds, selected_pos, selected_neg, args, id2entity, id2relation)



            train_triples = (train_real_triples * balance_times) + psd_triples
            train_neg_triples = train_real_neg_triples + psd_neg_triples
            if distill_samples is not None:
                train_triples = train_triples + [tri for tri, _, _ in distill_samples]



        elif fun == "train_projector":
            # train_triples = train_real_triples
            # train_neg_triples = read_triple(os.path.join(args.data_path, 'train_neg.tsv'), entity2id, relation2id)
            # pass

            psd_triples, psd_neg_triples, balance_times, selected_pos, selected_neg = read_psd_triples(
                                                                           len(train_real_triples), args.gate_psd_use_ratio,
                                                                           args.balance_psd, triple_preds, args.gate_balance_ratio)
            should_save_module_diag = args.save_diagnostics and (args.diagnostics_all_modules or fun == "train_relation")
            if should_save_module_diag:
                save_pseudo_label_diagnostics(fun, triple_preds, selected_pos, selected_neg, args, id2entity, id2relation)

            train_triples = (train_real_triples * balance_times) + psd_triples
            train_neg_triples = train_real_neg_triples + psd_neg_triples
            train_weights = (
                [args.real_sample_weight] * (len(train_real_triples) * balance_times) +
                [args.gate_pseudo_sample_weight] * len(psd_triples) +
                [args.real_sample_weight] * len(train_real_neg_triples) +
                [args.gate_pseudo_sample_weight] * len(psd_neg_triples)
            )


        # elif fun in ("train_projector_pure", "train_relation_pure", "train_self_pure"):
            # aug_times = 542 // len(train_real_triples)  # The number 542 has no special meaning. 500, 510, etc are both ok.
            # if aug_times == 0:
            #     train_triples = train_real_triples
            #     train_neg_triples = read_triple(os.path.join(args.data_path, 'train_neg.tsv'), entity2id,
            #                                     relation2id)
            # else:
            #     train_triples = train_real_triples * aug_times
            #     train_neg_triples = read_triple(f"{args.data_path}/../full_drugcentral/train_neg.tsv", entity2id, relation2id)
            #     train_neg_triples = train_neg_triples[:len(train_triples)]
        elif fun in ("train_projector_pure", "train_relation_pure", "train_self_pure"):
            if args.aug_pure_train:
                pass
            else:
                train_triples = train_real_triples
                train_neg_triples = train_real_neg_triples
        else:
            raise ValueError

        valid_triples = read_triple(os.path.join(args.data_path, 'valid.tsv'), entity2id, relation2id)
        test_triples = read_triple(os.path.join(args.data_path, 'test.tsv'), entity2id, relation2id)
        valid_neg_triples = read_triple(os.path.join(args.data_path, 'valid_neg.tsv'), entity2id, relation2id)
        test_neg_triples = read_triple(os.path.join(args.data_path, 'test_neg.tsv'), entity2id, relation2id)

        uses_self_features = fun in (
            "train_self",
            "train_self_pure",
            "train_projector",
            "train_projector_pure",
        )
        if args.self_encoder == "pretrained_embed" and uses_self_features:
            dataset_cls = SelfEmbeddingDataset
        elif args.self_encoder == "hybrid_embed" and uses_self_features:
            dataset_cls = HybridSelfDataset
        else:
            dataset_cls = SelfDataset

        def make_dataset(pos_triples, neg_triples, sample_weights=None):
            if dataset_cls is SelfEmbeddingDataset:
                return dataset_cls(pos_triples, neg_triples, self_ent_id2smiles, self_ent_id2seq, sample_weights)
            if dataset_cls is HybridSelfDataset:
                return dataset_cls(pos_triples, neg_triples, ent_id2smiles, ent_id2seq,
                                   self_ent_id2smiles, self_ent_id2seq, sample_weights)
            return dataset_cls(pos_triples, neg_triples, ent_id2smiles, ent_id2seq, sample_weights)

        if distill_samples is not None:
            train_dataset = make_dataset(train_triples, train_neg_triples, train_weights)
            base_len = len(train_triples) - len(distill_samples)
            for i in range(base_len, len(train_triples)):
                tri, _, weight = distill_samples[i - base_len]
                train_dataset.samples[i] = (tri, -1, weight)
        else:
            train_dataset = make_dataset(train_triples, train_neg_triples, train_weights)

        train_dataloader = DataLoader(train_dataset,
                                      batch_size=args.train_batch_size,
                                      shuffle=True,
                                      num_workers=max(1, args.cpu_num // 100),
                                      collate_fn=dataset_cls.collate_fn,
                                      )
        valid_dataloader = DataLoader(make_dataset(valid_triples, valid_neg_triples),
                                      batch_size=args.train_batch_size,
                                      shuffle=False,
                                      num_workers=max(1, args.cpu_num // 100),
                                      collate_fn=dataset_cls.collate_fn
                                      )
        test_dataloader = DataLoader(make_dataset(test_triples, test_neg_triples),
                                     batch_size=args.train_batch_size,
                                     shuffle=False,
                                     num_workers=max(1, args.cpu_num // 100),
                                     collate_fn=dataset_cls.collate_fn
                                     )

        if fun in ("train_self", "train_relation", "train_projector"):
            pseudo_rows = ([("soft", tri, score) for tri, _, score in distill_samples]
                           if distill_samples is not None else
                           [("pos", tri, score) for tri, score in selected_pos] +
                           [("neg", tri, score) for tri, score in selected_neg])
            # Verify the pseudo records are exactly those referenced by the final Dataset.
            dataset_pseudo = train_dataset.samples[len(train_real_triples) * balance_times:len(train_triples)]
            if distill_samples is None:
                dataset_pseudo += train_dataset.samples[len(train_triples) + len(train_real_neg_triples):]
            assert sorted(row[0] for row in dataset_pseudo) == sorted(row[1] for row in pseudo_rows)
            source_key = {"train_self": "psd_label_kge", "train_relation": "psd_label_self"}.get(fun)
            audit_training_selection(
                args.dataset, fun, pseudo_rows, len(train_dataset), *protected_split_lists,
                id2entity, id2relation, os.path.join(ensure_diag_dir(args), fun + "__leakage_guard.csv"),
                prefilter_removed=candidate_removed.get(source_key, []),
                drug_signatures=identity_drugs, target_signatures=identity_targets,
                audit_metadata=args.revision_audit_metadata)
        print(f"len of train set: {len(train_triples)}")
        print(f"len of train neg set: {len(train_neg_triples)}")
        valid_eval_triples = valid_triples + valid_neg_triples
        test_eval_triples = test_triples + test_neg_triples
        valid_labels = [1] * len(valid_triples) + [0] * len(valid_neg_triples)
        test_labels = [1] * len(test_triples) + [0] * len(test_neg_triples)
        gate_expert_valid = None

        rev.seed_stage(args.seed, fun + ':optimization')
        if fun in ("train_relation", "train_relation_pure"):
            if not rel_model:
                model = RelationModel(args.hidden_dim, kge_model.entity_embedding).to(args.device)
            else:
                model = rel_model

            if fun == "train_relation_pure" and self_init_rng_state is None:
                self_init_rng_state = capture_random_states()
                print("[seed] captured Self RNG state before Relation training")

            # if fun == "train_relation_pure":
            #     model.freeze_embeddings()
            # else:
            #     model.unfreeze_embeddings()
            model.freeze_embeddings()

        elif fun in ("train_self", "train_self_pure"):
            if args.self_encoder == "pretrained_embed":
                model = SelfEmbedModel(
                    args.hidden_dim,
                    args.self_drug_embed_dim,
                    args.self_protein_embed_dim,
                    args.self_embed_dropout,
                ).to(args.device)
            elif args.self_encoder == "hybrid_embed":
                model = HybridSelfModel(
                    args.hidden_dim,
                    esm_model,
                    args.self_drug_embed_dim,
                    args.self_protein_embed_dim,
                    args.self_embed_dropout,
                ).to(args.device)
            else:
                model = SelfModel(args.hidden_dim, esm_model).to(args.device)
            # model = SelfFAModel(args.hidden_dim, esm_model).to(args.device)


        else:
            def count_paras(model):
                total_param = 0
                learnable_paras = 0
                print("MODEL DETAILS:\n")
                # print(model)
                for param in model.parameters():
                    # print(param.data.size())
                    if param.requires_grad == True:
                        learnable_paras += np.prod(list(param.data.size()))
                    total_param += np.prod(list(param.data.size()))
                return total_param, learnable_paras

            # print(count_paras(self_model))
            rel_model.freeze_embeddings()
            # print(count_paras(rel_model))
            model = GateModel(rel_model, self_model, args.double_layer).to(args.device)
            # print(count_paras(model))
            # exit(0)  # FOR DEBUG
            model.freeze()
            model.zero_grad(set_to_none=True)
            if args.gate_free:
                print("[anchor-gate] --gate_free is ignored: Self/Relation experts stay frozen during Gate training.")
            if "train_projector" in fun and args.gate_legacy_fusion:
                args.gate_selective_complement = False
                args.gate_supervised_complement = False
                args.gate_local_competence = False
                args.gate_local_competence_supervision = False
                args.gate_local_competence_override_loss_labels = False
                args.gate_adaptive_cap_loss_weight = 0.0
                if args.gate_adaptive_budget_strategy == "gap_exp":
                    args.gate_adaptive_budget_strategy = "linear"
                args.gate_adaptive_budget_min = max(
                    args.gate_adaptive_budget_min,
                    args.gate_legacy_fusion_min_budget,
                )
                print("[anchor-gate] legacy_fusion enabled: using old-style Gate fusion "
                      "budget and disabling complement/local-cap constraints; "
                      "fallback/relation/self logic is unchanged.")
            if "train_projector" in fun:
                self_acc, self_auc, self_aupr, rel_acc, rel_auc, rel_aupr = model.evaluate_experts(valid_dataloader, args)
                gate_expert_valid = {
                    "self": (self_acc, self_auc, self_aupr),
                    "relation": (rel_acc, rel_auc, rel_aupr),
                }
                gate_anchor_name, gate_anchor_stats = choose_gate_anchor(gate_expert_valid, args, valid_n=len(valid_labels))
                anchor_prior_is_self = gate_anchor_name == "self"
                model.set_anchor_mode("safe_free", anchor_prior_is_self=anchor_prior_is_self)
                weak_name = "relation" if anchor_prior_is_self else "self"
                anchor_acc, anchor_auc, anchor_aupr = gate_expert_valid[gate_anchor_name]
                weak_acc, weak_auc, weak_aupr = gate_expert_valid[weak_name]
                rel_aupr_gap = max(0.0, anchor_aupr - weak_aupr)
                rel_auc_gap = max(0.0, anchor_auc - weak_auc)
                reliability_gap = (args.gate_complement_reliability_aupr_weight * rel_aupr_gap +
                                   args.gate_complement_reliability_auc_weight * rel_auc_gap)
                complement_reliability = math.exp(
                    -reliability_gap / max(args.gate_complement_reliability_tau, 1e-8)
                )
                complement_reliability = min(1.0, max(args.gate_complement_reliability_min,
                                                      complement_reliability))
                model.set_complement_reliability(complement_reliability, {
                    "anchor": gate_anchor_name,
                    "weak": weak_name,
                    "aupr_gap": rel_aupr_gap,
                    "auc_gap": rel_auc_gap,
                    "weighted_gap": reliability_gap,
                })
                anchor_decision_text = ", ".join(
                    f"{item['metric']}={item['winner']}"
                    f"(diff={item['diff']:.4f},gap={item['gap']:.4f})"
                    for item in gate_anchor_stats["decisions"]
                )
                print(f"[anchor-gate] anchor_select strategy=hierarchical, "
                      f"selected_by={gate_anchor_stats['selected_by']}, "
                      f"anchor={gate_anchor_name}, decisions=[{anchor_decision_text}], "
                      f"acc_diff={gate_anchor_stats['acc_diff']:.4f}, "
                      f"acc_guard_gap={gate_anchor_stats['acc_guard_gap']:.4f}, "
                      f"acc_guard_metric_gap={gate_anchor_stats['acc_guard_metric_gap']:.4f}, "
                      f"acc_guard_self_metric_ok={gate_anchor_stats['acc_guard_self_metric_ok']}, "
                      f"acc_guard_relation_metric_ok={gate_anchor_stats['acc_guard_relation_metric_ok']}")
                print(f"[anchor-gate] complement_reliability={complement_reliability:.4f}, "
                      f"weak={weak_name}, aupr_gap={rel_aupr_gap:.4f}, auc_gap={rel_auc_gap:.4f}, "
                      f"weighted_gap={reliability_gap:.4f}, tau={args.gate_complement_reliability_tau:.4f}")
                if args.gate_local_competence:
                    lc_features, lc_weak_win, lc_anchor_win, lc_stats = build_gate_local_competence_bank(
                        model, valid_dataloader, args, anchor_prior_is_self
                    )
                    model.set_local_competence_bank(lc_features, lc_weak_win, lc_anchor_win, lc_stats)
                    print(f"[anchor-gate] local_competence n={lc_stats.get('n', 0)}, "
                          f"weak_win_rate={lc_stats.get('weak_win_rate', 0.0):.4f}, "
                          f"anchor_win_rate={lc_stats.get('anchor_win_rate', 0.0):.4f}, "
                          f"self_only={lc_stats.get('self_only', 0)}, "
                          f"rel_only={lc_stats.get('rel_only', 0)}, "
                          f"both_correct={lc_stats.get('both_correct', 0)}, "
                          f"both_wrong={lc_stats.get('both_wrong', 0)}, "
                          f"k={args.gate_local_competence_k}, tau={args.gate_local_competence_tau:.4f}, "
                          f"scale={args.gate_local_competence_scale:.4f}, "
                          f"bias={args.gate_local_competence_bias:.4f}")
                if args.gate_adaptive_budget:
                    valid_self_classes = list()
                    valid_rel_classes = list()
                    valid_labels_for_budget = list()
                    with torch.no_grad():
                        for budget_batch in valid_dataloader:
                            smiles_feats, seq_feats = budget_batch[0], budget_batch[1]
                            labels, heads, tails = budget_batch[2], budget_batch[3], budget_batch[4]
                            smiles_feats, seq_feats = model._move_self_inputs(smiles_feats, seq_feats, args.device)
                            heads = heads.to(args.device)
                            tails = tails.to(args.device)
                            self_outs = model.self_model(smiles_feats, seq_feats)
                            rel_outs = model.relation_model(heads, tails)
                            valid_self_classes += self_outs.argmax(1).cpu().tolist()
                            valid_rel_classes += rel_outs.argmax(1).cpu().tolist()
                            valid_labels_for_budget += labels.tolist()
                    self_correct = [pred == y for pred, y in zip(valid_self_classes, valid_labels_for_budget)]
                    rel_correct = [pred == y for pred, y in zip(valid_rel_classes, valid_labels_for_budget)]
                    if anchor_prior_is_self:
                        weak_only = [r and not s for s, r in zip(self_correct, rel_correct)]
                    else:
                        weak_only = [s and not r for s, r in zip(self_correct, rel_correct)]
                    both_wrong = [not s and not r for s, r in zip(self_correct, rel_correct)]
                    valid_n = max(1, len(valid_labels_for_budget))
                    expert_aupr_gap = abs(self_aupr - rel_aupr)
                    expert_auc_gap = abs(self_auc - rel_auc)
                    expert_acc_gap = abs(self_acc - rel_acc)
                    if args.gate_legacy_fusion:
                        expert_gap = expert_aupr_gap
                    else:
                        expert_gap = (
                            args.gate_budget_aupr_weight * expert_aupr_gap +
                            args.gate_budget_auc_weight * expert_auc_gap +
                            args.gate_budget_acc_weight * expert_acc_gap
                        )
                    weak_only_ratio = sum(weak_only) / valid_n
                    both_wrong_ratio = sum(both_wrong) / valid_n
                    if args.gate_adaptive_budget_strategy == "gap_exp":
                        gap_confidence = math.exp(-expert_gap / max(args.gate_gap_budget_tau, 1e-8))
                        adaptive_budget = (args.gate_adaptive_budget_min +
                                           (args.gate_adaptive_budget_max - args.gate_adaptive_budget_min) *
                                           gap_confidence)
                        adaptive_prior = (args.gate_gap_high_prior +
                                          (args.gate_gap_low_prior - args.gate_gap_high_prior) *
                                          gap_confidence)
                        if expert_gap < args.gate_piecewise_gap_low:
                            budget_regime = "low_gap"
                        elif expert_gap < args.gate_piecewise_gap_high:
                            budget_regime = "mid_gap"
                        else:
                            budget_regime = "high_gap"
                        if args.gate_adaptive_prior:
                            args.gate_anchor_prior_logit = adaptive_prior
                    elif args.gate_adaptive_budget_strategy == "piecewise":
                        gap_confidence = None
                        if expert_gap < args.gate_piecewise_gap_low:
                            adaptive_budget = args.gate_piecewise_low_gap_budget
                            adaptive_prior = args.gate_piecewise_low_gap_prior
                            budget_regime = "low_gap"
                        elif expert_gap < args.gate_piecewise_gap_high:
                            adaptive_budget = args.gate_piecewise_mid_gap_budget
                            adaptive_prior = args.gate_piecewise_mid_gap_prior
                            budget_regime = "mid_gap"
                        else:
                            adaptive_budget = args.gate_piecewise_high_gap_budget
                            adaptive_prior = args.gate_piecewise_high_gap_prior
                            budget_regime = "high_gap"
                        if args.gate_adaptive_prior:
                            args.gate_anchor_prior_logit = adaptive_prior
                    else:
                        adaptive_budget = (args.gate_adaptive_budget_base -
                                           args.gate_adaptive_budget_gap_scale * expert_gap +
                                           args.gate_adaptive_budget_weak_only_scale * weak_only_ratio -
                                           args.gate_adaptive_budget_both_wrong_scale * both_wrong_ratio)
                        adaptive_prior = args.gate_anchor_prior_logit
                        gap_confidence = None
                        budget_regime = "linear"
                    adaptive_budget = min(args.gate_adaptive_budget_max,
                                          max(args.gate_adaptive_budget_min, adaptive_budget))
                    budget_stats = {
                        "expert_gap": expert_gap,
                        "expert_aupr_gap": expert_aupr_gap,
                        "expert_auc_gap": expert_auc_gap,
                        "expert_acc_gap": expert_acc_gap,
                        "weak_only_ratio": weak_only_ratio,
                        "both_wrong_ratio": both_wrong_ratio,
                        "gap_confidence": gap_confidence,
                    }
                    model.set_adaptive_budget(adaptive_budget, budget_stats, regime=budget_regime)
                    gap_confidence_msg = "none" if gap_confidence is None else f"{gap_confidence:.4f}"
                    print(f"[anchor-gate] adaptive_budget={adaptive_budget:.4f}, "
                          f"strategy={args.gate_adaptive_budget_strategy}, regime={budget_regime}, "
                          f"legacy_fusion={args.gate_legacy_fusion}, "
                          f"prior_logit={args.gate_anchor_prior_logit:.4f}, "
                          f"gap_confidence={gap_confidence_msg}, tau={args.gate_gap_budget_tau:.4f}, "
                          f"base={args.gate_adaptive_budget_base:.4f}, gap={expert_gap:.4f}, "
                          f"aupr_gap={expert_aupr_gap:.4f}, auc_gap={expert_auc_gap:.4f}, "
                          f"acc_gap={expert_acc_gap:.4f}, "
                          f"gap_weights=({args.gate_budget_aupr_weight:.2f},"
                          f"{args.gate_budget_auc_weight:.2f},"
                          f"{args.gate_budget_acc_weight:.2f}), "
                          f"weak_only={weak_only_ratio:.4f}, both_wrong={both_wrong_ratio:.4f}, "
                          f"min={args.gate_adaptive_budget_min:.4f}, max={args.gate_adaptive_budget_max:.4f}")
                print(f"[anchor-gate] valid experts: self_aupr={self_aupr:.4f}, rel_aupr={rel_aupr:.4f}, "
                      f"gap={abs(self_aupr - rel_aupr):.4f}, gate_type=safe_free, "
                      f"prior={'self' if anchor_prior_is_self else 'relation'}")

        rollback_state = None
        rollback_valid_aupr = None
        rollback_valid_auc = None
        rollback_valid_acc = None
        rollback_test_aupr = None
        should_track_rollback = args.relation_valid_rollback and fun == "train_relation"
        should_save_module_diag = args.save_diagnostics and (args.diagnostics_all_modules or fun == "train_relation")
        if should_save_module_diag:
            before_valid_summary = save_prediction_diagnostics(f"{fun}_before", "valid", model, valid_dataloader,
                                                               valid_eval_triples, valid_labels, args, id2entity, id2relation)
            before_test_summary = save_prediction_diagnostics(f"{fun}_before", "test", model, test_dataloader,
                                                              test_eval_triples, test_labels, args, id2entity, id2relation)
            if should_track_rollback:
                rollback_valid_aupr = before_valid_summary.get("aupr")
                rollback_valid_auc = before_valid_summary.get("auc")
                rollback_valid_acc = before_valid_summary.get("confusion_0_5", {}).get("acc")
                rollback_test_aupr = before_test_summary.get("aupr")
        elif should_track_rollback:
            rollback_valid_acc, rollback_valid_auc, rollback_valid_aupr = model.evaluate(valid_dataloader, args)
            _, _, rollback_test_aupr = model.evaluate(test_dataloader, args)

        if should_track_rollback:
            rollback_state = clone_state_dict(model)
            print(f"[rollback] relation before tune valid_aupr={rollback_valid_aupr:.4f}, test_aupr={rollback_test_aupr:.4f}")


        # if "train_projector" in fun:
        #     learning_rate = 1e-2
        # else:
        #     learning_rate = 1e-3
        if "train_projector" in fun and "full" not in args.data_path:
            weight_decay = args.gate_weight_decay
            learning_rate = args.gate_learning_rate
            # if_save_opt = args.save_opt
        else:
            weight_decay = args.module_weight_decay
            learning_rate = args.module_learning_rate
            # if_save_opt = args.save_opt

        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate, weight_decay=weight_decay)
        loss_fn = nn.CrossEntropyLoss()

        # if fun not in ["train_projector", "train_projector_pure"]:
        #     if_save = args.save_opt
        # else:
        #     if_save = False
        # if_save = args.save_opt  # DEBUG

        if "train_projector" in fun:
            es_pat = 5
        elif "train_self" in fun:
            es_pat = 5
        else:
            es_pat = 2
        es = EarlyStopping(args.model_path, args.save_opt, args.save_thre, args.save_mul, fun, patience=es_pat)



        selected = rev.BestState()
        if should_track_rollback and args.s2r_distill:
            initial_metrics = model.evaluate(valid_dataloader, args)
            selected.consider(initial_metrics[2], -1, lambda: clone_state_dict(model), initial_metrics)
        distill_weight = args.s2r_distill_weight
        distill_best_valid_aupr = rollback_valid_aupr if should_track_rollback and args.s2r_distill else float("-inf")
        distill_best_state = clone_state_dict(model) if should_track_rollback and args.s2r_distill else None
        stage_epoch_count = 0
        for i in range(max_ephs):
            if args.s2r_distill and fun == "train_relation" and hasattr(model, "train_distill_epoch"):
                loss = model.train_distill_epoch(train_dataloader, optimizer, args, distill_weight)
            else:
                loss = model.train_epoch(train_dataloader, loss_fn, optimizer, args)
            acc, auc, aupr = model.evaluate(valid_dataloader, args)
            print("[revision-epoch] stage={} epoch={} loss={} valid_acc={} valid_auc={} valid_aupr={}".format(fun, i, loss, acc, auc, aupr))
            selected.consider(aupr, i, lambda: clone_state_dict(model), (acc, auc, aupr))
            if args.s2r_distill and fun == "train_relation" and should_track_rollback:
                if aupr >= distill_best_valid_aupr + args.s2r_distill_valid_delta:
                    distill_best_valid_aupr = aupr
                    distill_best_state = clone_state_dict(model)
                    distill_weight = min(args.s2r_distill_weight_max, distill_weight * args.s2r_distill_weight_up)
                else:
                    if distill_best_state is not None:
                        restore_state_dict(model, distill_best_state)
                    distill_weight = max(args.s2r_distill_weight_min, distill_weight * args.s2r_distill_weight_down)
            stage_epoch_count = i + 1
            if_stop, _ = es(aupr, model)
            if if_stop:
                break
        if selected.state is None:
            raise RuntimeError("No finite validation-selected state for " + fun)
        restore_state_dict(model, selected.state)
        acc, auc, aupr = model.evaluate(valid_dataloader, args)
        rev.assert_metric_tuple((acc, auc, aupr), selected.metrics)
        best_gate_valid_acc, best_gate_valid_auc, best_gate_valid_aupr = acc, auc, aupr
        test_acc, test_auc, test_aupr = model.evaluate(test_dataloader, args)
        opt_test_aupr = test_aupr
        rev.write_json(Path(args.revision_run_dir) / (fun + '.selection.json'), {
            "epoch": selected.epoch, "epochs_run": stage_epoch_count,
            "valid_metrics": list(selected.metrics), "selection": "strict_validation_aupr",
            "train_samples": len(train_dataset), "seed": args.seed, "variant": args.revision_variant})
        after_valid_aupr = None
        after_valid_auc = None
        after_valid_acc = None
        after_test_aupr = None
        if should_save_module_diag:
            after_valid_summary = save_prediction_diagnostics(f"{fun}_after", "valid", model, valid_dataloader,
                                                              valid_eval_triples, valid_labels, args, id2entity, id2relation)
            after_test_summary = save_prediction_diagnostics(f"{fun}_after", "test", model, test_dataloader,
                                                             test_eval_triples, test_labels, args, id2entity, id2relation)
            after_valid_aupr = after_valid_summary.get("aupr")
            after_valid_auc = after_valid_summary.get("auc")
            after_valid_acc = after_valid_summary.get("confusion_0_5", {}).get("acc")
            after_test_aupr = after_test_summary.get("aupr")
        elif should_track_rollback:
            after_valid_acc, after_valid_auc, after_valid_aupr = model.evaluate(valid_dataloader, args)
            _, _, after_test_aupr = model.evaluate(test_dataloader, args)

        if should_track_rollback:
            tolerance = args.rollback_min_delta
            rollback_valid_n = None
            if should_save_module_diag:
                rollback_valid_n = before_valid_summary.get("num_samples")
            if args.rollback_adaptive_min_delta and rollback_valid_n:
                valid_p = min(max(rollback_valid_aupr if rollback_valid_aupr is not None else 0.5, 1e-6), 1.0 - 1e-6)
                se_delta = args.rollback_valid_se_scale * math.sqrt(valid_p * (1.0 - valid_p) / max(1, rollback_valid_n))
                tolerance = max(tolerance, se_delta)
            keep_tuned = after_valid_aupr is not None and rollback_valid_aupr is not None and after_valid_aupr >= rollback_valid_aupr + tolerance
            robust_reasons = []
            if args.relation_robust_rollback:
                before_valid_auc = before_valid_summary.get("auc") if should_save_module_diag else rollback_valid_auc
                before_valid_acc = before_valid_summary.get("confusion_0_5", {}).get("acc") if should_save_module_diag else rollback_valid_acc
                if before_valid_auc is not None and after_valid_auc is not None:
                    min_auc = before_valid_auc - args.rollback_auc_tolerance
                    if after_valid_auc < min_auc:
                        keep_tuned = False
                        robust_reasons.append(f"auc_drop:{after_valid_auc:.4f}<{min_auc:.4f}")
                if before_valid_acc is not None and after_valid_acc is not None:
                    min_acc = before_valid_acc - args.rollback_acc_tolerance
                    if after_valid_acc < min_acc:
                        keep_tuned = False
                        robust_reasons.append(f"acc_drop:{after_valid_acc:.4f}<{min_acc:.4f}")
                if args.rollback_require_valid_fp_not_worse and should_save_module_diag:
                    before_fp = before_valid_summary.get("confusion_0_5", {}).get("fp")
                    after_fp = after_valid_summary.get("confusion_0_5", {}).get("fp")
                    if before_fp is not None and after_fp is not None and after_fp > before_fp + args.rollback_fp_tolerance:
                        keep_tuned = False
                        robust_reasons.append(f"fp_worse:{after_fp}>{before_fp}+{args.rollback_fp_tolerance}")
            rule_keep_tuned = keep_tuned
            if args.revision_variant == "no_outer_rollback":
                keep_tuned = True
            decision = "keep_tuned" if keep_tuned else "rollback_to_before"
            print(f"[rollback] relation after tune valid_aupr={after_valid_aupr:.4f}, test_aupr={after_test_aupr:.4f}")
            if args.rollback_adaptive_min_delta:
                print(f"[rollback] adaptive_min_delta={tolerance:.6f}, valid_n={rollback_valid_n}, "
                      f"se_scale={args.rollback_valid_se_scale:.4f}")
            if args.relation_robust_rollback:
                reason_text = ",".join(robust_reasons) if robust_reasons else "passed"
                print(f"[rollback] robust valid_auc before={before_valid_auc:.4f}, after={after_valid_auc:.4f}, "
                      f"valid_acc before={before_valid_acc:.4f}, after={after_valid_acc:.4f}, reason={reason_text}")
            print(f"[rollback] decision={decision}, min_delta={tolerance:.6f}")
            if not keep_tuned:
                restore_state_dict(model, rollback_state)
                test_acc, test_auc, test_aupr = model.evaluate(test_dataloader, args)
                opt_test_aupr = rollback_test_aupr if rollback_test_aupr is not None else test_aupr
                print(f"[rollback] restored relation before tune. restored test acc:{test_acc:.4f}, auc:{test_auc:.4f}, aupr:{test_aupr:.4f}#")
            else:
                opt_test_aupr = after_test_aupr if after_test_aupr is not None else opt_test_aupr

            if should_save_module_diag:
                save_prediction_diagnostics(f"{fun}_final_{decision}", "valid", model, valid_dataloader,
                                            valid_eval_triples, valid_labels, args, id2entity, id2relation)
                save_prediction_diagnostics(f"{fun}_final_{decision}", "test", model, test_dataloader,
                                            test_eval_triples, test_labels, args, id2entity, id2relation)
                rollback_summary = {
                    "dataset": args.dataset,
                    "stage": fun,
                    "decision": decision,
                    "min_delta": tolerance,
                    "base_min_delta": args.rollback_min_delta,
                    "rollback_adaptive_min_delta": args.rollback_adaptive_min_delta,
                    "rollback_valid_n": rollback_valid_n,
                    "rollback_valid_se_scale": args.rollback_valid_se_scale,
                    "before_valid_aupr": rollback_valid_aupr,
                    "after_valid_aupr": after_valid_aupr,
                    "before_valid_auc": before_valid_summary.get("auc") if should_save_module_diag else rollback_valid_auc,
                    "after_valid_auc": after_valid_auc,
                    "before_valid_acc": before_valid_summary.get("confusion_0_5", {}).get("acc") if should_save_module_diag else rollback_valid_acc,
                    "after_valid_acc": after_valid_acc,
                    "before_test_aupr": rollback_test_aupr,
                    "after_test_aupr": after_test_aupr,
                    "final_is_rollback": not keep_tuned,
                    "rule_would_keep": rule_keep_tuned,
                    "outer_guard_enabled": args.revision_variant != "no_outer_rollback",
                    "relation_robust_rollback": args.relation_robust_rollback,
                    "robust_reasons": robust_reasons,
                    "pseudo_ratio": args.self_psd_use_ratio,
                    "self_balance_ratio": args.self_balance_ratio,
                    "module_learning_rate": args.module_learning_rate,
                    "module_weight_decay": args.module_weight_decay,
                    "use_reliable_pseudo": args.use_reliable_pseudo,
                    "hybrid_agreement_ratio": args.hybrid_agreement_ratio,
                    "agreement_pseudo_weight": args.agreement_pseudo_weight,
                    "exploration_pseudo_weight": args.exploration_pseudo_weight,
                    "r2s_pseudo_weight": args.r2s_pseudo_weight,
                    "s2r_distill": args.s2r_distill,
                    "s2r_distill_weight": args.s2r_distill_weight,
                    "s2r_ranking_weight": args.s2r_ranking_weight,
                    "seed": args.seed,
                }
                summary_path = os.path.join(ensure_diag_dir(args), f"{start_time}__{fun}.rollback.summary.json")
                write_json(rollback_summary, summary_path)
                print(f"[rollback] summary saved {summary_path}")

        gate_fallback_enabled = args.gate_accept_delta is not None or args.gate_fallback_margin >= 0
        if "train_projector" in fun and gate_expert_valid is not None and gate_fallback_enabled:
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
            raw_gate_opt_test_aupr = opt_test_aupr
            if use_fallback:
                test_self_acc, test_self_auc, test_self_aupr, test_rel_acc, test_rel_auc, test_rel_aupr = model.evaluate_experts(test_dataloader, args)
                gate_expert_test = {
                    "self": (test_self_acc, test_self_auc, test_self_aupr),
                    "relation": (test_rel_acc, test_rel_auc, test_rel_aupr),
                }
                test_acc, test_auc, test_aupr = gate_expert_test[best_expert_name]
                opt_test_aupr = test_aupr
            accept_weight_text = ""
            if args.gate_accept_delta is not None and args.gate_accept_metric == "combined":
                accept_weight_text = (
                    f"accept_weights=({aupr_w:.3f},{auc_w:.3f}), "
                    f"adaptive_weights={args.gate_accept_adaptive_weights}, "
                )
            print("[gate-fallback] "
                  f"best_gate_valid_aupr={best_gate_valid_aupr:.4f}, "
                  f"best_gate_valid_auc={best_gate_valid_auc:.4f}, "
                  f"best_gate_valid_acc={best_gate_valid_acc:.4f}, "
                  f"best_expert={best_expert_name}, best_expert_valid_aupr={best_expert_valid:.4f}, "
                  f"best_expert_valid_auc={best_expert_auc:.4f}, "
                  f"best_expert_valid_acc={best_expert_acc:.4f}, "
                  f"anchor_selected_by={gate_anchor_stats['selected_by']}, "
                  f"fallback_selected_by={fallback_expert_stats['selected_by']}, "
                  f"fallback_aupr_diff={fallback_expert_stats['diff']:.4f}, "
                  f"fallback_aupr_gap={fallback_expert_stats['gap']:.4f}, "
                  f"fallback_acc_diff={fallback_expert_stats['acc_diff']:.4f}, "
                  f"fallback_acc_gap={fallback_expert_stats['acc_gap']:.4f}, "
                  f"fallback_acc_guard_aupr_gap={fallback_expert_stats['acc_guard_aupr_gap']:.4f}, "
                  f"fallback_acc_tiebreak_aupr_tol={fallback_expert_stats['acc_tiebreak_aupr_tol']:.4f}, "
                  f"fallback_acc_tiebreak_allowed={fallback_expert_stats['acc_tiebreak_allowed']}, "
                  f"fallback_self_metric_ok={fallback_expert_stats['self_metric_ok']}, "
                  f"fallback_relation_metric_ok={fallback_expert_stats['relation_metric_ok']}, "
                  f"margin={args.gate_fallback_margin:.4f}, "
                  f"accept_delta={args.gate_accept_delta}, "
                  f"accept_metric={args.gate_accept_metric}, "
                  f"accept_gain={gate_accept_gain:.4f}, "
                  f"aupr_gain={gate_aupr_gain:.4f}, auc_gain={gate_auc_gain:.4f}, "
                  f"{accept_weight_text}"
                  f"adaptive_accept_delta={adaptive_accept_delta}, "
                  f"accept_valid_n={valid_n_for_accept}, "
                  f"accept_se_scale={args.gate_accept_se_scale:.4f}, "
                  f"auc_tolerance={args.gate_auc_tolerance:.4f}, "
                  f"pareto_ok={gate_pareto_ok}, "
                  f"pareto_aupr_tol={args.gate_accept_pareto_aupr_tolerance:.4f}, "
                  f"pareto_expert_gap_threshold={pareto_expert_gap_threshold}, "
                  f"pareto_gap_scale={args.gate_accept_pareto_expert_gap_scale:.4f}, "
                  f"gate_acc_ok={gate_acc_ok}, gate_acc_guard_gap={gate_acc_guard_gap}, "
                  f"gate_saturation_ok={gate_saturation_accept_ok}, "
                  f"gate_saturation_noninferior_ok={gate_saturation_noninferior_ok}, "
                  f"gate_saturation_ref={gate_saturation_ref}, "
                  f"saturation_noninferior_level={args.gate_accept_saturation_noninferior_level:.4f}, "
                  f"saturation_aupr_tol={args.gate_accept_saturation_aupr_tolerance:.4f}, "
                  f"saturation_guard={args.gate_saturation_guard}, "
                  f"saturation_level={args.gate_saturation_level:.4f}, "
                  f"saturation_acc_gap={args.gate_saturation_acc_gap:.4f}, "
                  f"fallback_saturation_guard={fallback_expert_stats['saturation_guard']}, "
                  f"anchor_saturation_guard={gate_anchor_stats['saturation_guard']}, "
                  f"gate_aupr_ok={gate_aupr_ok}, gate_auc_ok={gate_auc_ok}, rule={fallback_rule}, "
                  f"decision={'fallback' if use_fallback else 'gate'}, "
                  f"raw_gate_opt_test_aupr={raw_gate_opt_test_aupr:.4f}, "
                  f"final_test_aupr={opt_test_aupr:.4f}")

        if "train_projector" in fun:
            test_acc, test_auc, test_aupr = rev.finalize_gate(
                model, args, valid_dataloader, test_dataloader,
                valid_eval_triples, test_eval_triples, id2entity, id2relation,
                {"predictor": best_expert_name if use_fallback else "gate",
                 "fallback_expert": best_expert_name, "rule": fallback_rule,
                 "anchor_prior_is_self": bool(model.anchor_prior_is_self)})
            opt_test_aupr = test_aupr
        else:
            test_acc, test_auc, test_aupr = model.evaluate(test_dataloader, args)
            opt_test_aupr = test_aupr
            save_prediction_diagnostics(fun + "_selected", "valid", model, valid_dataloader,
                                        valid_eval_triples, valid_labels, args, id2entity, id2relation)
            save_prediction_diagnostics(fun + "_selected", "test", model, test_dataloader,
                                        test_eval_triples, test_labels, args, id2entity, id2relation)
        if args.save and "train_projector" not in fun:
            save2file(model, args.model_path, start_time, info=fun)
        if test_acc is None or test_auc is None or test_aupr is None:
            test_acc, test_auc, test_aupr = model.evaluate(test_dataloader, args)
            opt_test_aupr = max(opt_test_aupr, test_aupr)
            print(f"[final-eval] {fun}: test acc:{test_acc:.4f}, auc:{test_auc:.4f}, aupr:{test_aupr:.4f}#")
        current_time = time.strftime("%Y_%m_%d_%H%M%S", time.localtime())
        print(f"End training at time {current_time}")
        print(f"opt test aupr {opt_test_aupr:.4f}")


        return model, test_acc, test_auc, test_aupr


    def set_random_seeds(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        dgl.seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    set_random_seeds(args.seed)


    gc.collect()
    torch.cuda.empty_cache()

    # args.device = auto_select_device(True, args.device_num, list(range(8)), strategy="random")
    if hasattr(args, "device") and args.device is not None:
        args.device = torch.device(f"cuda:{args.device}" if int(args.device) >= 0 else "cpu")
    elif hasattr(args, "device_num") and args.device_num >= 0:
        args.device = torch.device(f"cuda:{args.device_num}")
    else:
        args.device = torch.device("cpu")
    print(f"[config] device={args.device}")

    args.data_path = os.path.join(args.revision_project_root, "var_data", args.dataset)
    args.model_path = os.path.join(args.revision_run_dir, "models")
    args.pkl_path = os.path.join(args.revision_run_dir, "predictions")
    os.makedirs(args.model_path, exist_ok=True)
    os.makedirs(args.pkl_path, exist_ok=True)
    if args.save_diagnostics:
        config_path = os.path.join(ensure_diag_dir(args), f"{start_time}__run_config.json")
        serializable_args = {key: str(value) if key == "device" else value for key, value in vars(args).items()}
        write_json(serializable_args, config_path)
        print(f"[diagnostics] run config saved {config_path}")

    args.adv = True
    args.gate_free = True
    # args.rel_free = True
    args.balance_psd = True
    if args.baseline:
        args.load_kge_model = None
    print("{args.rel_psd_use_ratio} {args.self_psd_use_ratio} {args.kge_cartesian_ratio} {args.self_cartesian_ratio}")
    print(f"{args.rel_psd_use_ratio} {args.self_psd_use_ratio} {args.kge_cartesian_ratio} {args.self_cartesian_ratio}")


    if not args.baseline:
        import esm

    entity2id = dict()
    id2entity = dict()
    with open(os.path.join(f"{args.data_path}/../", 'entities.dict')) as fin:
        for line in fin:
            eid, entity = line.strip().split('\t')
            entity2id[entity] = int(eid)
            id2entity[int(eid)] = entity

    relation2id = dict()
    id2relation = dict()
    with open(os.path.join(f"{args.data_path}/../", 'relations.dict')) as fin:
        for line in fin:
            rid, relation = line.strip().split('\t')
            relation2id[relation] = int(rid)
            id2relation[int(rid)] = relation

    protected_split_lists = [read_triple(os.path.join(args.data_path, name), entity2id, relation2id)
                             for name in rev.SPLIT_FILES]
    identity_drugs, identity_targets, normalization = load_entity_signatures(
        os.path.join(args.data_path, "../ent_id2smiles.csv"),
        os.path.join(args.data_path, "../ent_id2seq.csv"))
    rev.write_json(Path(args.revision_run_dir) / "identity_normalization.json", normalization)
    candidate_removed = {}
    n_entity = len(entity2id)
    n_relation = len(relation2id)

    if not args.baseline:
        esm_model, esm_alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
        esm_model = esm_model.to(args.device)
        esm_converter = esm_alphabet.get_batch_converter()
        ent_id2seq, ent_id2smiles = prepare_self_esm_data(f"{args.data_path}/../ent_id2seq.csv",
                                                          f"{args.data_path}/../ent_id2smiles.csv", esm_converter)
        self_ent_id2smiles, self_ent_id2seq = ent_id2smiles, ent_id2seq
        if args.self_encoder in ("pretrained_embed", "hybrid_embed"):
            self_ent_id2smiles, self_ent_id2seq, drug_dim, protein_dim = load_pretrained_self_embeddings(args)
            args.self_drug_embed_dim = drug_dim
            args.self_protein_embed_dim = protein_dim


    if args.load_kge_model:
        print("**************************load kge model******************************")
        kge_model = load_model_to_device(args.model_path, args.device, load_kge_model=args.load_kge_model)
    elif args.load_rel_model or args.load_tuned_rel_model:
        pass
    else:
        print("******************Start training kge************************")
        kge_model, kge_acc, kge_auc, kge_aupr = train_kge(args)

    if args.baseline:
        return kge_acc, kge_auc, kge_aupr

    if args.load_rel_model:
        print("***********************load relation model******************************")
        rel_model = load_model_to_device(args.model_path, args.device, load_rel_model=args.load_rel_model)
        self_init_rng_state = capture_random_states()
        print("[seed] captured Self RNG state after loading Relation")
    elif args.load_tuned_rel_model:
        pass
    else:
        print("***********************Start train relation projector******************************")
        rel_model, rel_acc, rel_auc, rel_aupr = train_module("train_relation_pure", args, kge_model=kge_model, max_ephs=args.rel_train_ephs)


    if args.kge_psd_filename:
        print("**************************load kge triple preds******************************")
        with open(f"{args.pkl_path}/{args.kge_psd_filename}", "rb") as fin:
            kge_triple_preds = pickle.load(fin)
    elif (args.load_self_model and args.gate_pure_train) or args.pure_train:
        pass
    else:
        print("***********************Start generating psd label kge************************")
        kge_triple_preds = gen_psd_label("psd_label_kge", args, rel_model)


    if not args.load_self_model:
        print("************************Start training self model*****************************")
        if args.self_module_seed is not None:
            print(f"[seed] reset before Self training: explicit seed {args.self_module_seed}")
            set_random_seeds(args.self_module_seed)
        elif self_init_rng_state is not None:
            print("[seed] restored workflow-independent Self RNG state")
            restore_random_states(self_init_rng_state)
        else:
            print(f"[seed] Self RNG snapshot unavailable; reset to base seed {args.seed}")
            set_random_seeds(args.seed)
        if args.skip_r2s_pseudo:
            self_model, self_acc, self_auc, self_aupr = train_module(
                "train_self_pure", args, max_ephs=args.self_train_ephs)
        elif not args.pure_train:
            self_model, _, _, _ = train_module("train_self", args, kge_triple_preds, max_ephs=args.self_train_ephs)
        else:
            self_model, self_acc, self_auc, self_aupr = train_module("train_self_pure", args, max_ephs=args.self_train_ephs)
    else:
        print("**************************load self model******************************")
        self_model = load_model_to_device(args.model_path, args.device, load_self_model=args.load_self_model, esm_model=esm_model)


    if args.pure_train or (args.load_tuned_rel_model and args.gate_pure_train):
        pass
    elif not args.self_psd_filename:
        print("************************Start generating psd label self*****************************")
        self_triple_preds = gen_psd_label("psd_label_self", args, self_model)
    else:
        print("**************************load self triple preds******************************")
        with open(f"{args.pkl_path}/{args.self_psd_filename}", "rb") as fin:
            self_triple_preds = pickle.load(fin)



    if args.load_tuned_rel_model:
        print("***********************load relation model******************************")
        rel_model = load_model_to_device(args.model_path, args.device, load_rel_model=args.load_tuned_rel_model)
    elif args.pure_train or args.skip_relation_tune:
        if args.skip_relation_tune:
            print("***********************Skip self-to-relation tuning (ablation)******************************")
    else:
        print("***********************Start tune relation projector******************************")
        rel_model, _, _, _ = train_module("train_relation", args, self_triple_preds, rel_model=rel_model,
                                 max_ephs=args.rel_tune_ephs)


    print("***********************Start train gating model******************************")
    if not args.gate_pure_train and not args.pure_train:
        rev.seed_stage(args.seed, "gate_candidate_union")
        triple_preds = cut_long_preds(kge_triple_preds, self_triple_preds)
        _, _, _, _ = train_module("train_projector", args, triple_preds=triple_preds, rel_model=rel_model, self_model=self_model, max_ephs=args.gate_train_ephs)
    else:
        _, gate_acc, gate_auc, gate_aupr = train_module("train_projector_pure", args=args, rel_model=rel_model, self_model=self_model, max_ephs=args.gate_train_ephs)



    print("*************************exit*****************************")
    if args.pure_train:
        return (rel_acc, rel_auc, rel_aupr, self_acc, self_auc, self_aupr, gate_acc, gate_auc, gate_aupr)
# TILL HERE

def add_args(parser):

    parser.add_argument('--dataset', default='full_drugbank', type=str)
    parser.add_argument('--model', default='TransE', type=str)

    parser.add_argument('-de', '--double_entity_embedding', action='store_true')
    parser.add_argument('-dr', '--double_relation_embedding', action='store_true')
    parser.add_argument('-n', '--negative_sample_size', default=256,
                        type=int)  # only this and new arg field different from run.py before
    parser.add_argument('-d', '--hidden_dim', default=1000, type=int)
    parser.add_argument('-g', '--gamma', default=24, type=float)
    parser.add_argument('-adv', '--negative_adversarial_sampling', action='store_true')  # fill
    parser.add_argument('-a', '--adversarial_temperature', default=1.0, type=float)
    parser.add_argument('-r', '--regularization', default=0.0, type=float)
    parser.add_argument('--uni_weight', action='store_true',
                        help='Otherwise use subsampling weighting like in word2vec')
    parser.add_argument('--max_relation_steps', default=999999999999999999, type=int)  # do not limit max steps
    parser.add_argument('--warm_up_steps', default=999999999999999999,
                        type=int)  # TBIMP. let it never enter warm up mode

    parser.add_argument('-lr', '--learning_rate', default=0.0001, type=float)
    parser.add_argument('-cpu', '--cpu_num', default=50, type=int)
    parser.add_argument('--relation_valid_steps', default=11061, type=int)  # 10000
    parser.add_argument("--device", type=int, default=None, help="CUDA device id, compatible with the README command.")
    parser.add_argument("--device_num", type=int, default=-1)
    parser.add_argument("-wd", "--weight_decay", type=float, default=0)

    parser.add_argument('--train_batch_size', default=16, type=int)  # 16
    parser.add_argument("--relation_batch_size", default=1024, type=int)
    parser.add_argument('--test_batch_size', default=16, type=int, help='valid/test batch size')  # 512
    parser.add_argument("--load_kge_model", type=str,
                        default="2024-04-28_10_01_40.24__kgeSLHstd_main.py--save--dataset__a-10--device__6--gate__kge.pth")
    parser.add_argument("--load_self_model", type=str)
    parser.add_argument("--load_rel_model", type=str)  # kge + projector
    parser.add_argument("--load_tuned_rel_model", type=str)
    parser.add_argument("--kge_psd_filename", type=str)
    parser.add_argument("--self_psd_filename", type=str)
    parser.add_argument("--gate_free", action='store_true')
    parser.add_argument("--balance_psd", action="store_true")
    parser.add_argument("--double_layer", action="store_true")
    parser.add_argument("--save_mul", action="store_true")
    parser.add_argument("--save_opt", action="store_true")
    parser.add_argument("--save_thre", type=float, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--self_module_seed", type=int, default=None,
        help="Optional explicit seed applied immediately before Self initialization. "
             "By default, restore the workflow-independent RNG snapshot captured after Relation construction."
    )
    parser.add_argument(
        "--self_collapse_guard", action="store_true", default=True,
        help="Stop before pseudo-label/Gate stages when Self remains exactly at chance level."
    )
    parser.add_argument(
        "--no_self_collapse_guard", dest="self_collapse_guard", action="store_false",
        help="Disable the Self chance-level collapse guard."
    )
    parser.add_argument("--self_collapse_patience", type=int, default=2)
    parser.add_argument("--self_collapse_tolerance", type=float, default=1e-6)

    parser.add_argument("--rel_psd_use_ratio", type=float,
                        default=0.00003)  # 0.0002 sheet1 0.002 few dataset. -240503: 0.0005
    parser.add_argument("--self_psd_use_ratio", type=float,
                        default=0.0003)  # 0.0005 sheet1 train relation. 0.0001 sheet1 train projector. 0.05 few dataset. 0.0005
    parser.add_argument("--gate_psd_use_ratio", type=float, default=0.003)  # -240506: 0.0003
    parser.add_argument("--kge_cartesian_ratio", type=float, default=0.02)  # 0.1 sheet1 0.01 few dataset
    parser.add_argument("--self_cartesian_ratio", type=float, default=0.0002)  # 0.1 sheet1. 0.0002 few dataset
    parser.add_argument('--save', action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--pure_train", action="store_true")
    parser.add_argument("--gate_pure_train", action="store_true")
    parser.add_argument("--self_encoder", choices=["graph_esm", "pretrained_embed", "hybrid_embed"], default="graph_esm",
                        help="Self expert encoder. graph_esm keeps the original DGL+ESM1b model; pretrained_embed uses cached drug/protein embeddings; hybrid_embed fuses both.")
    parser.add_argument("--self_drug_embed_path", type=str, default="",
                        help="Path to a torch file containing {entity_id: drug_embedding}.")
    parser.add_argument("--self_protein_embed_path", type=str, default="",
                        help="Path to a torch file containing {entity_id: protein_embedding}.")
    parser.add_argument("--self_drug_embed_dim", type=int, default=0,
                        help="Inferred automatically when --self_encoder pretrained_embed is used.")
    parser.add_argument("--self_protein_embed_dim", type=int, default=0,
                        help="Inferred automatically when --self_encoder pretrained_embed is used.")
    parser.add_argument("--self_embed_dropout", type=float, default=0.2,
                        help="Dropout used by the pretrained-embedding self expert.")
    parser.add_argument("--rel_train_ephs", type=int, default=999999)  # 3
    parser.add_argument("--self_train_ephs", type=int, default=999999)  # 6 5
    parser.add_argument("--rel_tune_ephs", type=int, default=999999)  # 1
    parser.add_argument("--gate_train_ephs", type=int, default=999999)  # 15  4
    parser.add_argument("--self_balance_ratio", type=float, default=1.0)
    parser.add_argument("--rel_balance_ratio", type=float, default=0.3)  # -240503: 1
    parser.add_argument("--gate_balance_ratio", type=float, default=1.0)  # -240503: 1 -240506: 0.7
    parser.add_argument("--module_weight_decay", type=float, default=0)
    parser.add_argument("--gate_weight_decay", type=float, default=1e-2)
    parser.add_argument('--module_learning_rate', default=1e-3, type=float)
    parser.add_argument('--gate_learning_rate', default=1e-3, type=float)
    parser.add_argument('--gate_type', type=str, default="safe_free",
                        choices=("safe_free",),
                        help="Gate architecture: safe constrained free mixture.")
    parser.add_argument('--gate_anchor_prior_logit', '--gate_anchor_self_prior_logit',
                        dest='gate_anchor_prior_logit', type=float, default=1.5)
    parser.add_argument('--gate_fallback_margin', type=float, default=0.015,
                        help="Use validation-best expert instead of Gate when Gate valid AUPR is worse by more than this margin. Set <0 to disable.")
    parser.add_argument('--gate_fallback_expert_adaptive_gap', action="store_true",
                        help="Use validation-size-aware AUPR gap to select the fallback expert.")
    parser.add_argument('--gate_fallback_expert_aupr_gap', type=float, default=0.0,
                        help="Base AUPR gap required to prefer one expert as fallback.")
    parser.add_argument('--gate_fallback_expert_se_scale', type=float, default=0.30,
                        help="SE scale for validation-size-aware fallback expert AUPR gap.")
    parser.add_argument('--gate_fallback_expert_default', choices=["self", "relation", "metric"], default="relation",
                        help="Fallback expert tie-breaker when self/relation AUPR difference is not significant.")
    parser.add_argument('--gate_fallback_expert_acc_guard', action="store_true", default=True,
                        help="Avoid selecting a fallback expert whose valid ACC is clearly worse unless its AUPR advantage is large.")
    parser.add_argument('--gate_no_fallback_expert_acc_guard',
                        dest='gate_fallback_expert_acc_guard', action="store_false",
                        help="Disable valid-ACC guard for fallback expert selection.")
    parser.add_argument('--gate_fallback_expert_acc_gap', type=float, default=0.0,
                        help="Optional floor for valid ACC gap used by fallback expert ACC guard.")
    parser.add_argument('--gate_fallback_expert_acc_se_scale', type=float, default=0.20,
                        help="Validation-size-aware ACC guard threshold scale: scale / sqrt(valid_n).")
    parser.add_argument('--gate_fallback_expert_acc_guard_aupr_scale', type=float, default=1.0,
                        help="Required AUPR advantage, as a multiple of ACC guard threshold, to ignore the ACC guard.")
    parser.add_argument('--gate_fallback_expert_acc_tiebreak_aupr_tol', type=float, default=0.0,
                        help="Fallback ACC guard may override the AUPR-selected expert only when abs(self_aupr - relation_aupr) is within this tolerance.")
    parser.add_argument('--gate_accept_delta', type=float, default=None,
                        help="If set, use Gate only when its valid AUPR is at least best expert valid AUPR plus this delta.")
    parser.add_argument('--gate_accept_se_scale', type=float, default=0.10,
                        help="Adaptive Gate acceptance margin: max(gate_accept_delta, scale / sqrt(valid_n)).")
    parser.add_argument('--gate_accept_metric', choices=["aupr", "combined"], default="aupr",
                        help="Gate acceptance evidence: AUPR-only or weighted AUPR+AUC gain.")
    parser.add_argument('--gate_accept_aupr_weight', type=float, default=0.7,
                        help="AUPR gain weight when --gate_accept_metric combined.")
    parser.add_argument('--gate_accept_auc_weight', type=float, default=0.3,
                        help="AUC gain weight when --gate_accept_metric combined.")
    parser.add_argument('--gate_accept_adaptive_weights', action="store_true",
                        help="When using combined gate acceptance, derive AUPR/AUC weights from validation gain z-scores.")
    parser.add_argument('--gate_accept_acc_guard', action="store_true", default=True,
                        help="Reject Gate when its valid ACC is clearly worse than the fallback expert.")
    parser.add_argument('--gate_no_accept_acc_guard',
                        dest='gate_accept_acc_guard', action="store_false",
                        help="Disable valid-ACC guard for Gate acceptance.")
    parser.add_argument('--gate_accept_acc_guard_gap', type=float, default=0.0,
                        help="Optional floor for Gate accept valid ACC guard.")
    parser.add_argument('--gate_accept_acc_guard_se_scale', type=float, default=0.20,
                        help="Validation-size-aware Gate accept ACC guard threshold scale: scale / sqrt(valid_n).")
    parser.add_argument('--gate_accept_pareto_if_noninferior', action="store_true", default=True,
                        help="Accept Gate when valid AUPR is non-inferior and valid AUC is within tolerance, even if combined gain is below adaptive delta.")
    parser.add_argument('--gate_no_accept_pareto_if_noninferior',
                        dest='gate_accept_pareto_if_noninferior', action="store_false",
                        help="Disable Pareto non-inferiority Gate acceptance.")
    parser.add_argument('--gate_accept_pareto_aupr_tolerance', type=float, default=0.0,
                        help="Allowed valid AUPR drop for Pareto non-inferiority Gate acceptance.")
    parser.add_argument('--gate_accept_pareto_min_expert_aupr_gap', type=float, default=0.0,
                        help="Optional floor for the valid AUPR gap required before Pareto non-inferiority can accept Gate.")
    parser.add_argument('--gate_accept_pareto_expert_gap_scale', type=float, default=0.20,
                        help="Validation-size-aware expert dominance threshold scale: scale / sqrt(valid_n).")
    parser.add_argument('--gate_auc_tolerance', type=float, default=0.01,
                        help="With --gate_accept_delta, reject Gate if its valid AUC drops below the anchor expert by more than this value.")
    parser.add_argument('--gate_saturation_guard', action="store_true", default=True,
                        help="When valid AUPR/AUC are saturated, require the selected expert or Gate to be ACC-consistent.")
    parser.add_argument('--gate_no_saturation_guard',
                        dest='gate_saturation_guard', action="store_false",
                        help="Disable valid-metric saturation guard.")
    parser.add_argument('--gate_saturation_level', type=float, default=0.99,
                        help="AUPR and AUC level treated as validation-metric saturation.")
    parser.add_argument('--gate_saturation_acc_gap', type=float, default=0.0,
                        help="Minimum valid ACC advantage required under saturation. Default 0 means any ACC disadvantage is guarded.")
    parser.add_argument('--gate_accept_saturation_noninferior', action="store_true", default=True,
                        help="Accept Gate in high-valid-score regimes when AUPR/AUC are non-inferior and ACC guard passes.")
    parser.add_argument('--gate_no_accept_saturation_noninferior',
                        dest='gate_accept_saturation_noninferior', action="store_false",
                        help="Disable high-score non-inferiority Gate acceptance.")
    parser.add_argument('--gate_accept_saturation_noninferior_level', type=float, default=0.95,
                        help="Validation AUPR/AUC level from which high-score non-inferiority can accept Gate.")
    parser.add_argument('--gate_accept_saturation_aupr_tolerance', type=float, default=0.0,
                        help="Allowed valid AUPR drop for high-score non-inferiority Gate acceptance.")
    parser.add_argument('--gate_anchor_aupr_gap', type=float, default=0.0,
                        help="AUPR advantage required to cast an anchor-selection vote.")
    parser.add_argument('--gate_anchor_auc_gap', type=float, default=0.0,
                        help="AUC advantage required to cast an anchor-selection vote.")
    parser.add_argument('--gate_anchor_acc_gap', type=float, default=0.0,
                        help="ACC advantage required to cast an anchor-selection vote.")
    parser.add_argument('--gate_anchor_adaptive_gap', action="store_true",
                        help="Treat tiny expert metric differences as ties using a validation-size-aware margin.")
    parser.add_argument('--gate_anchor_gap_se_scale', type=float, default=0.25,
                        help="Fallback SE scale for validation-size-aware anchor gaps.")
    parser.add_argument('--gate_anchor_aupr_se_scale', type=float, default=0.30,
                        help="SE scale for adaptive AUPR anchor gap.")
    parser.add_argument('--gate_anchor_auc_se_scale', type=float, default=0.20,
                        help="SE scale for adaptive AUC anchor gap.")
    parser.add_argument('--gate_anchor_acc_se_scale', type=float, default=0.20,
                        help="SE scale for adaptive ACC anchor gap.")
    parser.add_argument('--gate_anchor_default', choices=["self", "relation", "metric"], default="relation",
                        help="Tie-breaker when AUPR/AUC/ACC are all within adaptive gaps.")
    parser.add_argument('--gate_anchor_acc_guard', action="store_true", default=True,
                        help="Avoid selecting an anchor whose valid ACC is clearly worse unless its AUPR/AUC advantage is large.")
    parser.add_argument('--gate_no_anchor_acc_guard',
                        dest='gate_anchor_acc_guard', action="store_false",
                        help="Disable valid-ACC guard for anchor selection.")
    parser.add_argument('--gate_anchor_acc_guard_gap', type=float, default=0.0,
                        help="Optional floor for valid ACC gap used by anchor ACC guard.")
    parser.add_argument('--gate_anchor_acc_guard_se_scale', type=float, default=0.20,
                        help="Validation-size-aware anchor ACC guard threshold scale: scale / sqrt(valid_n).")
    parser.add_argument('--gate_anchor_acc_guard_metric_scale', type=float, default=1.0,
                        help="Required AUPR/AUC advantage, as a multiple of ACC guard threshold, to ignore the anchor ACC guard.")
    parser.add_argument('--gate_anchor_aupr_weight', type=float, default=1.0,
                        help="Deprecated compatibility option; hierarchical anchor selection ignores metric weights.")
    parser.add_argument('--gate_anchor_auc_weight', type=float, default=0.0,
                        help="Deprecated compatibility option; hierarchical anchor selection ignores metric weights.")
    parser.add_argument('--gate_anchor_acc_weight', type=float, default=0.0,
                        help="Deprecated compatibility option; hierarchical anchor selection ignores metric weights.")
    parser.add_argument('--gate_pseudo_sample_weight', type=float, default=0.1)
    parser.add_argument('--gate_pseudo_weight_cap', type=float, default=0.2)
    parser.add_argument('--gate_safe_loss_weight', type=float, default=2.0)
    parser.add_argument('--gate_safe_margin', type=float, default=0.0)
    parser.add_argument('--gate_rank_loss_weight', type=float, default=1.0)
    parser.add_argument('--gate_rank_margin', type=float, default=0.0)
    parser.add_argument('--gate_anchor_loss_weight', type=float, default=1.0)
    parser.add_argument('--gate_defer_delta', type=float, default=0.02)
    parser.add_argument('--gate_selector_temperature', type=float, default=0.2)
    parser.add_argument('--gate_selector_pos_weight', type=float, default=3.0)
    parser.add_argument('--gate_non_prior_budget', '--gate_relation_budget',
                        dest='gate_non_prior_budget', type=float, default=0.2)
    parser.add_argument('--gate_budget_loss_weight', type=float, default=1.0)
    parser.add_argument('--gate_adaptive_budget', action="store_true",
                        help="Set the non-anchor expert budget from validation expert gap and complementarity.")
    parser.add_argument('--gate_legacy_fusion', action="store_true",
                        help="Use the old adaptive-v2 Gate fusion behavior while keeping current expert rollback/fallback logic.")
    parser.add_argument('--gate_legacy_fusion_min_budget', type=float, default=0.10,
                        help="Minimum non-anchor budget used when --gate_legacy_fusion is enabled.")
    parser.add_argument('--gate_adaptive_budget_strategy', type=str, default="linear",
                        choices=("linear", "piecewise", "gap_exp"))
    parser.add_argument('--gate_budget_aupr_weight', type=float, default=1.0,
                        help="AUPR-gap weight for adaptive weak-expert budget.")
    parser.add_argument('--gate_budget_auc_weight', type=float, default=0.5,
                        help="AUC-gap weight for adaptive weak-expert budget.")
    parser.add_argument('--gate_budget_acc_weight', type=float, default=0.25,
                        help="ACC-gap weight for adaptive weak-expert budget.")
    parser.add_argument('--gate_adaptive_prior', action="store_true",
                        help="Adjust gate_anchor_prior_logit together with the adaptive budget strategy.")
    parser.add_argument('--gate_adaptive_budget_base', type=float, default=0.2)
    parser.add_argument('--gate_adaptive_budget_min', type=float, default=0.08)
    parser.add_argument('--gate_adaptive_budget_max', type=float, default=0.35)
    parser.add_argument('--gate_adaptive_budget_gap_scale', type=float, default=1.5)
    parser.add_argument('--gate_adaptive_budget_weak_only_scale', type=float, default=0.8)
    parser.add_argument('--gate_adaptive_budget_both_wrong_scale', type=float, default=0.4)
    parser.add_argument('--gate_gap_budget_tau', type=float, default=0.03,
                        help="Temperature for gap_exp adaptive budget: smaller values decay non-anchor budget faster with expert valid gap.")
    parser.add_argument('--gate_gap_low_prior', type=float, default=0.5,
                        help="Anchor prior logit used by gap_exp when expert valid gap is near zero.")
    parser.add_argument('--gate_gap_high_prior', type=float, default=1.5,
                        help="Anchor prior logit approached by gap_exp when expert valid gap is large.")
    parser.add_argument('--gate_piecewise_gap_low', type=float, default=0.01)
    parser.add_argument('--gate_piecewise_gap_high', type=float, default=0.05)
    parser.add_argument('--gate_piecewise_low_gap_budget', type=float, default=0.35)
    parser.add_argument('--gate_piecewise_mid_gap_budget', type=float, default=0.10)
    parser.add_argument('--gate_piecewise_high_gap_budget', type=float, default=0.18)
    parser.add_argument('--gate_piecewise_low_gap_prior', type=float, default=0.5)
    parser.add_argument('--gate_piecewise_mid_gap_prior', type=float, default=1.5)
    parser.add_argument('--gate_piecewise_high_gap_prior', type=float, default=1.0)
    parser.add_argument('--gate_adaptive_cap_loss_weight', type=float, default=0.0,
                        help="Soft penalty weight for per-sample non-anchor weight above adaptive cap.")
    parser.add_argument('--gate_adaptive_cap_extra', type=float, default=0.15)
    parser.add_argument('--gate_adaptive_cap_min', type=float, default=0.05)
    parser.add_argument('--gate_adaptive_cap_max', type=float, default=0.4)
    parser.add_argument('--gate_adaptive_conf_scale', type=float, default=2.0)
    parser.add_argument('--gate_adaptive_margin_scale', type=float, default=1.0)
    parser.add_argument('--gate_adaptive_disagreement_scale', type=float, default=1.0)
    parser.add_argument('--gate_adaptive_regularization', action="store_true",
                        help="Scale gate anchor/rank/sparse/protect losses by adaptive budget regime.")
    parser.add_argument('--gate_low_gap_rank_scale', type=float, default=0.3)
    parser.add_argument('--gate_low_gap_anchor_scale', type=float, default=0.5)
    parser.add_argument('--gate_low_gap_sparse_scale', type=float, default=0.2)
    parser.add_argument('--gate_low_gap_protect_scale', type=float, default=0.2)
    parser.add_argument('--gate_mid_gap_rank_scale', type=float, default=1.0)
    parser.add_argument('--gate_mid_gap_anchor_scale', type=float, default=1.0)
    parser.add_argument('--gate_mid_gap_sparse_scale', type=float, default=1.0)
    parser.add_argument('--gate_mid_gap_protect_scale', type=float, default=2.0)
    parser.add_argument('--gate_high_gap_rank_scale', type=float, default=0.7)
    parser.add_argument('--gate_high_gap_anchor_scale', type=float, default=0.8)
    parser.add_argument('--gate_high_gap_sparse_scale', type=float, default=0.5)
    parser.add_argument('--gate_high_gap_protect_scale', type=float, default=1.0)
    parser.add_argument('--gate_contrast_loss_weight', type=float, default=0.05)
    parser.add_argument('--gate_contrast_margin', type=float, default=0.05)
    parser.add_argument('--gate_self_protect_loss_weight', type=float, default=0.1)
    parser.add_argument('--gate_sparse_loss_weight', type=float, default=0.05)
    parser.add_argument('--gate_logit_clip', type=float, default=0.0)
    parser.add_argument('--gate_grad_clip', type=float, default=5.0)
    parser.add_argument('--gate_selective_complement', action="store_true",
                        help="Use anchor-first sample-level complement: weak expert contributes only when sample evidence supports it.")
    parser.add_argument('--gate_supervised_complement', action="store_true",
                        help="Learn complement selector from labeled samples where weak/anchor expert losses are clearly different.")
    parser.add_argument('--gate_supervised_complement_loss_weight', type=float, default=0.0)
    parser.add_argument('--gate_supervised_complement_margin', type=float, default=0.05)
    parser.add_argument('--gate_supervised_complement_pos_weight', type=float, default=2.0)
    parser.add_argument('--gate_complement_delta', type=float, default=0.0)
    parser.add_argument('--gate_complement_temperature', type=float, default=0.2)
    parser.add_argument('--gate_complement_min_select', type=float, default=0.0)
    parser.add_argument('--gate_complement_max_weak_weight', type=float, default=1.0)
    parser.add_argument('--gate_complement_conf_scale', type=float, default=1.0)
    parser.add_argument('--gate_complement_margin_scale', type=float, default=1.0)
    parser.add_argument('--gate_complement_disagreement_scale', type=float, default=0.5)
    parser.add_argument('--gate_complement_reliability_tau', type=float, default=0.08,
                        help="Temperature for fold-level weak-expert reliability in selective complement.")
    parser.add_argument('--gate_complement_reliability_min', type=float, default=0.25,
                        help="Minimum fold-level reliability multiplier for the weak expert.")
    parser.add_argument('--gate_complement_reliability_aupr_weight', type=float, default=1.0,
                        help="Weight of valid AUPR gap when computing weak-expert reliability.")
    parser.add_argument('--gate_complement_reliability_auc_weight', type=float, default=0.5,
                        help="Weight of valid AUC gap when computing weak-expert reliability.")
    parser.add_argument('--gate_local_competence', action="store_true",
                        help="Use valid-set local competence to gate weak-expert complement at sample level.")
    parser.add_argument('--gate_local_competence_k', type=int, default=5,
                        help="Number of nearest valid samples for local weak/anchor competence.")
    parser.add_argument('--gate_local_competence_tau', type=float, default=1.0,
                        help="Temperature for distance-weighted local competence neighbors.")
    parser.add_argument('--gate_local_competence_exclude_self_eps', type=float, default=1e-7,
                        help="Exclude near-identical valid samples when local competence is evaluated on valid.")
    parser.add_argument('--gate_local_competence_scale', type=float, default=4.0,
                        help="Scale for converting local weak-anchor competence gap to a weak-expert gate.")
    parser.add_argument('--gate_local_competence_bias', type=float, default=0.0,
                        help="Required local weak-anchor competence gap before weak expert is favored.")
    parser.add_argument('--gate_local_competence_floor', type=float, default=0.0,
                        help="Minimum multiplier for local competence gate.")
    parser.add_argument('--gate_local_competence_supervision', action="store_true",
                        help="Use local competence agreement to denoise supervised complement labels.")
    parser.add_argument('--gate_local_competence_label_margin', type=float, default=0.05,
                        help="Minimum local competence gap for complement supervision.")
    parser.add_argument('--gate_local_competence_override_loss_labels', action="store_true",
                        help="Train complement selector directly from local competence labels instead of loss labels.")
    parser.add_argument('--gate_eval_diagnostics', action="store_true",
                        help="Print Gate-only expert/FP/FN diagnostics during Gate evaluation.")
    parser.add_argument('--aug_pure_train', action="store_true")
    parser.add_argument('--skip_r2s_pseudo', action="store_true",
                        help="Ablation: train the intrinsic expert without relation-to-self pseudo labels.")
    parser.add_argument('--skip_relation_tune', action="store_true",
                        help="Ablation: skip self-to-relation tuning while retaining the remaining pipeline.")
    parser.add_argument('--save_diagnostics', action="store_true",
                        help="Save prediction summaries, selected pseudo labels, rollback decisions, and run config.")
    parser.add_argument('--diagnostics_all_modules', action="store_true",
                        help="Also save before/after diagnostics for self and gate; relation-only is the default.")
    parser.add_argument('--relation_valid_rollback', action="store_true",
                        help="Rollback relation fine-tuning if valid AUPR does not improve.")
    parser.add_argument('--rollback_min_delta', type=float, default=0.005,
                        help="Minimum valid AUPR improvement required to keep tuned relation.")
    parser.add_argument('--rollback_adaptive_min_delta', action="store_true",
                        help="Increase relation rollback min_delta on tiny valid sets using a binomial SE heuristic.")
    parser.add_argument('--rollback_valid_se_scale', type=float, default=0.35,
                        help="SE scale for --rollback_adaptive_min_delta.")
    parser.add_argument('--relation_robust_rollback', action="store_true",
                        help="Keep tuned relation only when valid AUPR improves without unstable AUC/ACC/FP degradation.")
    parser.add_argument('--rollback_auc_tolerance', type=float, default=0.0,
                        help="Allowed valid AUC drop when --relation_robust_rollback is enabled.")
    parser.add_argument('--rollback_acc_tolerance', type=float, default=0.05,
                        help="Allowed valid ACC drop when --relation_robust_rollback is enabled.")
    parser.add_argument('--rollback_require_valid_fp_not_worse', action="store_true",
                        help="Rollback tuned relation if valid false positives increase beyond rollback_fp_tolerance.")
    parser.add_argument('--rollback_fp_tolerance', type=int, default=2,
                        help="Allowed valid FP increase when --rollback_require_valid_fp_not_worse is enabled.")
    parser.add_argument('--use_reliable_pseudo', action="store_true",
                        help="Use reliable pseudo-label selection, sample weighting, and best-valid self restore.")
    parser.add_argument('--best_valid_self', action="store_true",
                        help="Restore the self model checkpoint with the best valid AUPR.")
    parser.add_argument('--real_sample_weight', type=float, default=1.0)
    parser.add_argument('--r2s_pseudo_weight', type=float, default=0.5,
                        help="Pseudo-label weight for relation-to-self training.")
    parser.add_argument('--agreement_pseudo_weight', type=float, default=0.7,
                        help="Pseudo-label weight for agreement samples in self-to-relation training.")
    parser.add_argument('--exploration_pseudo_weight', type=float, default=0.3,
                        help="Pseudo-label weight for exploration samples in self-to-relation training.")
    parser.add_argument('--hybrid_agreement_ratio', type=float, default=0.7,
                        help="Fraction of agreement pseudo labels in hybrid self-to-relation selection.")
    parser.add_argument('--pseudo_head_limit', type=int, default=3,
                        help="Maximum selected pseudo labels per head before fallback fill.")
    parser.add_argument('--pseudo_tail_limit', type=int, default=3,
                        help="Maximum selected pseudo labels per tail before fallback fill.")
    parser.add_argument('--r2s_pos_threshold', type=float, default=0.9,
                        help="Relation-to-self positive pseudo-label confidence threshold.")
    parser.add_argument('--r2s_neg_threshold', type=float, default=0.1,
                        help="Relation-to-self negative pseudo-label confidence threshold.")
    parser.add_argument('--s2r_distill', action="store_true",
                        help="Use valid-guided soft/ranking distillation for self-to-relation fine-tuning.")
    parser.add_argument('--s2r_distill_weight', type=float, default=0.2,
                        help="Initial weight for self-to-relation soft/ranking distillation.")
    parser.add_argument('--s2r_distill_weight_min', type=float, default=0.02)
    parser.add_argument('--s2r_distill_weight_max', type=float, default=0.6)
    parser.add_argument('--s2r_distill_weight_up', type=float, default=1.2)
    parser.add_argument('--s2r_distill_weight_down', type=float, default=0.5)
    parser.add_argument('--s2r_distill_valid_delta', type=float, default=0.0,
                        help="Minimum valid AUPR improvement required to increase distillation weight.")
    parser.add_argument('--s2r_distill_pos_ratio', type=float, default=0.00015,
                        help="Candidate ratio for self-high, relation-uncertain positive distillation samples.")
    parser.add_argument('--s2r_distill_neg_ratio', type=float, default=0.00015,
                        help="Candidate ratio for self-low, relation-uncertain negative distillation samples.")
    parser.add_argument('--s2r_distill_agreement_ratio', type=float, default=0.00005,
                        help="Candidate ratio for low-risk agreement distillation samples.")
    parser.add_argument('--s2r_distill_pos_threshold', type=float, default=0.85)
    parser.add_argument('--s2r_distill_neg_threshold', type=float, default=0.15)
    parser.add_argument('--s2r_relation_uncertain_width', type=float, default=0.25,
                        help="Select disagreement samples where relation score is within 0.5 +/- width.")
    parser.add_argument('--s2r_ranking_weight', type=float, default=0.5)
    parser.add_argument('--s2r_ranking_margin', type=float, default=0.2)
    parser.add_argument('--s2r_ranking_pairs', type=int, default=128)
    # parser.add_argument("--load_entire_model", type=str)
    return parser


