"""Actual MoseDTI Gate rule, using Full's complete six-block Hybrid representation."""
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from esm_model import GateModel


class LegacyHybridGate(GateModel):
    def __init__(self, relation_model, self_model, if_double_layer):
        super().__init__(relation_model, self_model, if_double_layer)
        del self.free_head, self.complement_head
        h = self_model.entity_dim
        self.fc = (nn.Sequential(nn.Linear(8 * h, h), nn.ReLU(), nn.Linear(h, 2))
                   if if_double_layer else nn.Linear(8 * h, 2))
        self.kwargs["gate_type"] = "legacy_hybrid_8h"

    def freeze(self):
        for name, parameter in self.self_model.named_parameters():
            parameter.requires_grad = "esm_model." not in name
        for name, parameter in self.relation_model.named_parameters():
            parameter.requires_grad = name != "entity_embeddings"
        self.relation_model.freeze_embeddings()

    def _forward_with_aux(self, heads, tails, smiles, proteins, args=None):
        graph_inputs, drug_vectors = smiles
        tokens, protein_vectors = proteins
        local_drug = self.self_model.graph_branch.encode_compounds(graph_inputs)
        local_protein = self.self_model.graph_branch.encode_proteins(tokens)
        drug = self.self_model.drug_proj(drug_vectors.float())
        protein = self.self_model.protein_proj(protein_vectors.float())
        features = torch.cat((local_drug, local_protein, drug, protein, drug * protein, torch.abs(drug - protein)), 1)
        kg = torch.cat((self.relation_model.entity_embeddings[heads], self.relation_model.entity_embeddings[tails]), 1)
        weights = self.fc(torch.cat((kg, features), 1)).softmax(1)
        self_logits, relation_logits = self.self_model.fc(features), self.relation_model.fc(kg)
        logits = weights[:, :1] * self_logits + weights[:, 1:] * relation_logits
        zeros = weights[:, 0] * 0
        aux = {key: zeros for key in ("complement_select", "complement_select_raw", "local_weak_win",
                                      "local_anchor_win", "local_gap", "defer_prob", "alpha")}
        aux.update(weight=weights, res_self=self_logits, res_relation=relation_logits,
                   anchor_is_self=weights[:, 0], base_features=features)
        return logits, aux

    def train_epoch(self, loader, loss_fn, optimizer, args):
        self.train()
        self.freeze()
        epoch_loss = 0
        for batch in loader:
            smiles, proteins, labels, heads, tails = batch[:5]
            smiles, proteins = self._move_self_inputs(smiles, proteins, args.device)
            labels, heads, tails = labels.to(args.device), heads.to(args.device), tails.to(args.device)
            logits, _ = self._forward_with_aux(heads, tails, smiles, proteins, args)
            loss = F.cross_entropy(logits, labels)
            epoch_loss += loss.detach()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        optimizer.zero_grad()
        return epoch_loss
