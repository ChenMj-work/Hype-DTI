"""Runtime identity guards for pseudo-labelled DTI optimizer inputs."""

from __future__ import absolute_import, division, print_function

import csv
import hashlib
import os
import re


COLD_DATASET_MARKERS = ("cold", "coldstart", "cold_start", "_cs_", "-cs-")
PRIMARY_PROTECTED_SPLITS = (
    "train_pos", "train_neg", "valid_pos", "valid_neg", "test_pos", "test_neg",
)


def _pair(triple):
    return int(triple[0]), int(triple[2])


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def canonicalize_smiles(smiles, chem_module=None):
    text = str(smiles).strip()
    if not text:
        return None
    if chem_module is None:
        return "SMILES_RAW:" + text
    molecule = chem_module.MolFromSmiles(text)
    if molecule is None:
        return None
    try:
        key = chem_module.inchi.MolToInchiKey(molecule)
    except Exception:
        key = ""
    if key:
        return "INCHI_CONNECTIVITY:" + key.split("-", 1)[0]
    return "SMILES_CANONICAL:" + chem_module.MolToSmiles(molecule, canonical=True)


def load_entity_signatures(smiles_path, sequence_path):
    """Load identity-only signatures without consulting labels or predictions."""
    try:
        from rdkit import Chem
        chem_module = Chem
        smiles_method = "InChIKey connectivity block; canonical SMILES fallback"
    except ImportError:
        chem_module = None
        smiles_method = "raw SMILES fallback (RDKit unavailable)"

    drug_signatures = {}
    invalid_smiles = 0
    with open(smiles_path, "r", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if len(row) < 2:
                continue
            entity_id = int(row[0])
            value = canonicalize_smiles(row[1], chem_module)
            if value is None:
                invalid_smiles += 1
            else:
                drug_signatures[entity_id] = value

    target_signatures = {}
    with open(sequence_path, "r", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if len(row) < 2:
                continue
            sequence = "".join(row[1].split()).upper()
            if sequence:
                target_signatures[int(row[0])] = (
                    "SEQ_SHA256:" + hashlib.sha256(sequence.encode("ascii")).hexdigest().upper()
                )
    return drug_signatures, target_signatures, {
        "smiles_method": smiles_method,
        "rdkit_available": chem_module is not None,
        "drug_signature_count": len(drug_signatures),
        "target_signature_count": len(target_signatures),
        "invalid_smiles_count": invalid_smiles,
    }


def canonical_pair(triple, id2entity, drug_signatures=None, target_signatures=None):
    drug_signatures = drug_signatures or {}
    target_signatures = target_signatures or {}
    head, tail = _pair(triple)
    drug = drug_signatures.get(head, "ENTITY:" + str(id2entity[head]))
    target = target_signatures.get(tail, "ENTITY:" + str(id2entity[tail]))
    return drug, target


def is_cold_dataset(dataset):
    name = str(dataset).lower()
    return any(marker in name for marker in COLD_DATASET_MARKERS)


def parse_dataset_identity(dataset):
    match = re.match(r"^(.*?)(?:_10shots_)([0-9]+)$", str(dataset))
    if match:
        task = match.group(1).split("_cs_", 1)[0]
        return task, int(match.group(2))
    return str(dataset), ""


def make_protected_splits(train_pos, train_neg, valid_pos, valid_neg,
                          test_pos, test_neg, extra_protected_splits=None):
    result = {
        "train_pos": list(train_pos),
        "train_neg": list(train_neg),
        "valid_pos": list(valid_pos),
        "valid_neg": list(valid_neg),
        "test_pos": list(test_pos),
        "test_neg": list(test_neg),
    }
    for name, triples in (extra_protected_splits or {}).items():
        result[str(name)] = list(triples)
    return result


def _protected_indexes(protected_splits, id2entity, drug_signatures, target_signatures):
    canonical = {}
    exact = {}
    for split_name, triples in protected_splits.items():
        for triple in triples:
            key = canonical_pair(triple, id2entity, drug_signatures, target_signatures)
            canonical.setdefault(key, set()).add(split_name)
            exact.setdefault(_pair(triple), set()).add(split_name)
    return canonical, exact


def _heldout_entities(protected_splits):
    train = list(protected_splits.get("train_pos", [])) + list(protected_splits.get("train_neg", []))
    evaluation = []
    for name, triples in protected_splits.items():
        if name not in ("train_pos", "train_neg"):
            evaluation.extend(triples)
    train_drugs = {int(triple[0]) for triple in train}
    train_targets = {int(triple[2]) for triple in train}
    return (
        {int(triple[0]) for triple in evaluation} - train_drugs,
        {int(triple[2]) for triple in evaluation} - train_targets,
    )


def filter_protected_candidates(
    candidates,
    dataset,
    train_pos,
    train_neg,
    valid_pos,
    valid_neg,
    test_pos,
    test_neg,
    id2entity,
    drug_signatures=None,
    target_signatures=None,
    extra_protected_splits=None,
    source="candidate_pool",
):
    """Remove normalized pairs present in any protected split using identity only."""
    protected_splits = make_protected_splits(
        train_pos, train_neg, valid_pos, valid_neg, test_pos, test_neg,
        extra_protected_splits,
    )
    canonical_index, exact_index = _protected_indexes(
        protected_splits, id2entity, drug_signatures, target_signatures,
    )
    heldout_drugs, heldout_targets = _heldout_entities(protected_splits)
    enforce_cold = is_cold_dataset(dataset)

    kept = []
    removed = []
    protected_pair_removed = 0
    cold_entity_removed = 0
    for triple in candidates:
        canonical = canonical_pair(triple, id2entity, drug_signatures, target_signatures)
        matched_splits = sorted(canonical_index.get(canonical, ()))
        heldout_drug = int(triple[0]) in heldout_drugs
        heldout_target = int(triple[2]) in heldout_targets
        reasons = []
        if matched_splits:
            reasons.append("protected_pair")
            protected_pair_removed += 1
        if enforce_cold and (heldout_drug or heldout_target):
            reasons.append("cold_entity")
            cold_entity_removed += 1
        if reasons:
            exact_splits = exact_index.get(_pair(triple), set())
            removed.append({
                "triple": tuple(int(value) for value in triple),
                "normalized_drug": canonical[0],
                "normalized_target": canonical[1],
                "protected_splits": ";".join(matched_splits),
                "match_type": "exact_entity" if exact_splits else "normalized_identity",
                "heldout_drug": int(heldout_drug),
                "heldout_target": int(heldout_target),
                "removal_reason": ";".join(reasons),
                "source": source,
            })
            continue
        kept.append(triple)

    stats = {
        "input_count": len(candidates),
        "output_count": len(kept),
        "prefilter_detected_and_removed": protected_pair_removed,
        "prefilter_unique_normalized_pairs": len({
            (row["normalized_drug"], row["normalized_target"])
            for row in removed if "protected_pair" in row["removal_reason"]
        }),
        "cold_entity_removed": cold_entity_removed,
        "cold_entity_guard": enforce_cold,
        "protected_split_count": len(protected_splits),
    }
    return kept, stats, removed


def audit_training_selection(
    dataset,
    stage,
    optimizer_pseudo_samples,
    final_optimizer_sample_count,
    train_pos,
    train_neg,
    valid_pos,
    valid_neg,
    test_pos,
    test_neg,
    id2entity,
    id2relation,
    output_path,
    prefilter_removed=None,
    drug_signatures=None,
    target_signatures=None,
    extra_protected_splits=None,
    audit_metadata=None,
    enforce_cold_entities=None,
):
    """Audit final pseudo-labelled DataLoader inputs before optimizer use."""
    protected_splits = make_protected_splits(
        train_pos, train_neg, valid_pos, valid_neg, test_pos, test_neg,
        extra_protected_splits,
    )
    canonical_index, exact_index = _protected_indexes(
        protected_splits, id2entity, drug_signatures, target_signatures,
    )
    heldout_drugs, heldout_targets = _heldout_entities(protected_splits)
    if enforce_cold_entities is None:
        enforce_cold_entities = is_cold_dataset(dataset)

    prefilter_removed = list(prefilter_removed or [])
    metadata = dict(audit_metadata or {})
    task_type, fold = parse_dataset_identity(dataset)
    normalized_inputs = []
    violations = []
    for rank, (kind, triple, score) in enumerate(optimizer_pseudo_samples):
        triple = tuple(int(value) for value in triple)
        normalized = canonical_pair(triple, id2entity, drug_signatures, target_signatures)
        matched_splits = sorted(canonical_index.get(normalized, ()))
        heldout_drug = triple[0] in heldout_drugs
        heldout_target = triple[2] in heldout_targets
        violation_types = []
        if matched_splits:
            violation_types.append("protected_pair")
        if enforce_cold_entities and (heldout_drug or heldout_target):
            violation_types.append("cold_entity")
        record = {
            "rank": rank,
            "kind": kind,
            "triple": triple,
            "score": float(score),
            "normalized_drug": normalized[0],
            "normalized_target": normalized[1],
            "protected_splits": ";".join(matched_splits),
            "match_type": "exact_entity" if exact_index.get(_pair(triple)) else "normalized_identity",
            "heldout_drug": int(heldout_drug),
            "heldout_target": int(heldout_target),
            "violation_types": ";".join(violation_types),
        }
        normalized_inputs.append(record)
        if violation_types:
            violations.append(record)

    prefilter_count = sum(
        1 for row in prefilter_removed
        if "protected_pair" in row.get("removal_reason", "")
    )
    postfilter_overlap = sum(
        1 for row in normalized_inputs
        if "protected_pair" in row["violation_types"]
    )
    postfilter_cold_overlap = sum(
        1 for row in normalized_inputs
        if "cold_entity" in row["violation_types"]
    )
    summary = {
        "dataset": dataset,
        "fold": fold,
        "task_type": task_type,
        "stage": stage,
        "protected_split_set": ";".join(protected_splits),
        "prefilter_detected_and_removed": prefilter_count,
        "postfilter_optimizer_overlap": postfilter_overlap,
        "postfilter_cold_entity_overlap": postfilter_cold_overlap,
        "final_optimizer_sample_count": int(final_optimizer_sample_count),
        "final_optimizer_pseudo_sample_count": len(normalized_inputs),
        "config_sha256": metadata.get("config_sha256", ""),
        "code_version": metadata.get("code_version", ""),
        "kge_checkpoint_path": metadata.get("kge_checkpoint_path", ""),
        "kge_checkpoint_sha256": metadata.get("kge_checkpoint_sha256", ""),
        "assertion_location": "post_dataloader_pre_optimizer_step",
        "cold_entity_guard": int(bool(enforce_cold_entities)),
    }

    rows = []
    for rank, removed in enumerate(prefilter_removed):
        triple = tuple(removed["triple"])
        row = dict(summary)
        row.update({
            "record_type": "prefilter_removed", "kind": "candidate", "rank": rank,
            "head_id": triple[0], "relation_id": triple[1], "tail_id": triple[2],
            "head": id2entity[triple[0]], "relation": id2relation[triple[1]],
            "tail": id2entity[triple[2]], "score": "",
            "normalized_drug": removed["normalized_drug"],
            "normalized_target": removed["normalized_target"],
            "protected_splits": removed.get("protected_splits", ""),
            "match_type": removed.get("match_type", ""),
            "heldout_drug": removed.get("heldout_drug", 0),
            "heldout_target": removed.get("heldout_target", 0),
            "source": removed.get("source", "candidate_pool"), "status": "REMOVED",
            "violation_types": removed.get("removal_reason", "protected_pair"),
        })
        rows.append(row)

    for item in normalized_inputs:
        triple = item["triple"]
        row = dict(summary)
        row.update({
            "record_type": "optimizer_pseudo_input", "kind": item["kind"], "rank": item["rank"],
            "head_id": triple[0], "relation_id": triple[1], "tail_id": triple[2],
            "head": id2entity[triple[0]], "relation": id2relation[triple[1]],
            "tail": id2entity[triple[2]], "score": item["score"],
            "normalized_drug": item["normalized_drug"], "normalized_target": item["normalized_target"],
            "protected_splits": item["protected_splits"], "match_type": item["match_type"],
            "heldout_drug": item["heldout_drug"], "heldout_target": item["heldout_target"],
            "source": "final_dataloader", "status": "FAIL" if item["violation_types"] else "PASS",
            "violation_types": item["violation_types"],
        })
        rows.append(row)

    if not rows:
        row = dict(summary)
        row.update({"record_type": "summary", "status": "PASS"})
        rows.append(row)

    fieldnames = [
        "dataset", "fold", "task_type", "stage", "record_type", "kind", "rank",
        "head_id", "relation_id", "tail_id", "head", "relation", "tail", "score",
        "normalized_drug", "normalized_target", "protected_split_set", "protected_splits",
        "match_type", "heldout_drug", "heldout_target", "source",
        "prefilter_detected_and_removed", "postfilter_optimizer_overlap",
        "postfilter_cold_entity_overlap", "final_optimizer_sample_count",
        "final_optimizer_pseudo_sample_count", "config_sha256", "code_version",
        "kge_checkpoint_path", "kge_checkpoint_sha256", "assertion_location",
        "cold_entity_guard", "status", "violation_types",
    ]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    if postfilter_overlap or postfilter_cold_overlap:
        preview = ", ".join(
            "{}:{}".format(_pair(row["triple"]), row["violation_types"])
            for row in violations[:5]
        )
        raise RuntimeError(
            "Dynamic leakage audit failure before optimizer step: stage={}, "
            "postfilter_optimizer_overlap={}, postfilter_cold_entity_overlap={}. "
            "See {}. First violations: {}".format(
                stage, postfilter_overlap, postfilter_cold_overlap, output_path, preview,
            )
        )

    print(
        "[leakage-guard] stage={} prefilter_detected_and_removed={} "
        "postfilter_optimizer_overlap=0 final_optimizer_samples={} "
        "final_optimizer_pseudo_samples={} assertion_location={} saved={}".format(
            stage, prefilter_count, final_optimizer_sample_count, len(normalized_inputs),
            summary["assertion_location"], output_path,
        )
    )
    return rows
