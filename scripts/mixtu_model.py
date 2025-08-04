# mixtu_model.py
import torch
import torch.nn as nn
from transformers import AutoModel

class MixtU(nn.Module):
    def __init__(self, model_name='bert-base-uncased', hidden_dim=768, device='cpu'):
        super().__init__()
        self.device = device
        self.hidden_dim = hidden_dim
        self.backbone = AutoModel.from_pretrained(model_name)
        self.sentence_classifier = nn.Linear(hidden_dim, 1)
        self.transition_detector = nn.Linear(hidden_dim * 4, 1)
        self.arbiter = nn.Linear(hidden_dim * 2 + 3, 2)
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(self, input_ids, attention_mask, sentence_repr_indices, labels=None):
        """Forward pass for the MixtU model."""
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        
        # Extract sentence representations ([CLS] or [SEP] tokens)
        h = []
        for i in range(input_ids.size(0)):
             h.append(last_hidden_state[i, sentence_repr_indices[i]])
        
        max_sents = max(s.size(0) for s in h) if h else 0
        if max_sents == 0: 
            return {"total_loss": torch.tensor(0.0, device=self.device)}

        padded_h = torch.zeros(len(h), max_sents, self.hidden_dim, device=self.device)
        sent_mask = torch.zeros(len(h), max_sents, dtype=torch.bool, device=self.device)
        for i, sents in enumerate(h):
            padded_h[i, :sents.size(0)] = sents
            sent_mask[i, :sents.size(0)] = True

        # Sentence Classifier
        z_class = self.sentence_classifier(padded_h).squeeze(-1)
        p_class = torch.sigmoid(z_class)

        # Handle single-sentence documents
        if padded_h.shape[1] <= 1:
            loss = self.bce_loss(z_class[sent_mask], labels[sent_mask]) if labels is not None else None
            return {"p_class": p_class, "total_loss": loss, "sent_mask": sent_mask}

        # Transition Detector
        h_i, h_i_plus_1 = padded_h[:, :-1, :], padded_h[:, 1:, :]
        d_i = h_i_plus_1 - h_i
        h_prod = h_i * h_i_plus_1
        
        trans_input = torch.cat([h_i, h_i_plus_1, d_i, h_prod], dim=-1)
        z_trans = self.transition_detector(trans_input).squeeze(-1)
        p_trans = torch.sigmoid(z_trans)
        
        # Arbiter
        arbiter_input = torch.cat([
            h_i, h_i_plus_1, 
            z_trans.unsqueeze(-1), 
            z_class[:, :-1].unsqueeze(-1), 
            z_class[:, 1:].unsqueeze(-1)
        ], dim=-1)
        z_arb = self.arbiter(arbiter_input)

        # Loss Calculation (if training)
        if labels is not None:
            class_mask = sent_mask
            trans_mask = sent_mask[:, :-1] & sent_mask[:, 1:]
            
            # Sentence classification loss
            loss_class = self.bce_loss(z_class[class_mask], labels[class_mask])
            
            # Transition detection loss
            y_i, y_i_plus_1 = labels[:, :-1], labels[:, 1:]
            t_truth = (y_i != y_i_plus_1).float()
            loss_trans = self.bce_loss(z_trans[trans_mask], t_truth[trans_mask])
            
            # Arbiter loss (weighted by conflict score)
            conflict_score = torch.abs(p_trans - torch.abs(p_class[:, 1:] - p_class[:, :-1]))
            sg_conflict_score = conflict_score.detach() # Stop gradient
            
            z_arb_i, z_arb_i_plus_1 = z_arb[:, :, 0], z_arb[:, :, 1]
            loss_arb_i = self.bce_loss(z_arb_i[trans_mask], y_i[trans_mask])
            loss_arb_i_plus_1 = self.bce_loss(z_arb_i_plus_1[trans_mask], y_i_plus_1[trans_mask])
            weighted_arb_loss = sg_conflict_score[trans_mask] * (loss_arb_i + loss_arb_i_plus_1)
            
            loss_arb = weighted_arb_loss.mean() if weighted_arb_loss.numel() > 0 else torch.tensor(0.0, device=self.device)
            total_loss = loss_class + loss_trans + loss_arb
            
            return {"total_loss": total_loss}
        
        # Return predictions for inference
        return {"p_class": p_class, "p_trans": p_trans, "z_arb": z_arb, "sent_mask": sent_mask}
