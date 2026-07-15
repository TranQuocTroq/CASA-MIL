"""CASA-MIL: Cross-modal Attention Semantic-Aligned Multiple Instance Learning.

Architecture overview
---------------------
1. DynamicPositionalEncoding  — sinusoidal PE interpolated to the actual slice
   count of each patient bag.
2. Spatial Transformer        — single-layer TransformerEncoder for inter-slice
   context modelling.
3. Visual Adapter             — lightweight bottleneck MLP (n → n/8 → n) that
   refines per-slice representations after self-attention.
4. Semantic-guided Attention  — per-class attention scorer whose logits are
   biased by cosine similarity between slice features and learnable text anchors
   (fixed anchor + trainable shift, std=0.005).
5. Clinical Logic Gate        — parameter-free constraint that suppresses
   disease probabilities when the Normal class is predicted:
   P_disease = P_disease × (1 − P_Normal).
6. FocalLoss + clinical penalty.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Element-wise binary focal loss for multi-label classification.

    Args:
        alpha: Balancing factor for the rare positive class (default 0.25).
        gamma: Focusing exponent; higher values down-weight easy examples
               (default 2.0).
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        pt   = prob * targets + (1 - prob) * (1 - targets)
        focal_weight = (1 - pt) ** self.gamma
        bce  = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        return (focal_weight * bce).mean()


class DynamicPositionalEncoding(nn.Module):
    """Sinusoidal positional encoding with run-time length interpolation.

    Because the number of slices varies per patient, the pre-computed PE matrix
    (of length ``max_len``) is linearly interpolated to match the actual
    sequence length at forward time.

    Args:
        d_model: Feature dimension.
        max_len: Maximum pre-computed sequence length (default 300).
    """

    def __init__(self, d_model: int, max_len: int = 300) -> None:
        super().__init__()
        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add interpolated PE to slice features.

        Args:
            x: Feature tensor of shape (S, D) where S is the number of slices.

        Returns:
            Tensor of same shape with positional encoding added.
        """
        seq_len    = x.size(0)
        pe_exp     = self.pe.unsqueeze(0).permute(0, 2, 1)           # (1, D, max_len)
        pe_resized = F.interpolate(pe_exp, size=seq_len, mode="linear", align_corners=True)
        pe_final   = pe_resized.permute(0, 2, 1).squeeze(0)          # (S, D)
        return x + pe_final


class CASA_MIL(nn.Module):
    """CASA-MIL model for few-shot multi-label brain MRI classification.

    Args:
        num_classes: Number of output classes (default 5).
        feat_dim: Dimension of input slice features from the image encoder.
        text_anchors: Fixed text anchor tensor of shape (num_classes, text_dim),
                      produced by the UniMed-CLIP text encoder.
        dropout: Dropout probability used throughout the network (default 0.3).
        clinical_weight: Weight of the clinical consistency penalty in the total
                         loss (default 0.3).
    """

    def __init__(
        self,
        num_classes: int = 5,
        feat_dim: int = 768,
        text_anchors: torch.Tensor = None,
        dropout: float = 0.3,
        clinical_weight: float = 0.3,
    ) -> None:
        super().__init__()

        if text_anchors is None:
            raise ValueError("text_anchors must be provided.")

        self.num_classes     = num_classes
        self.clinical_weight = clinical_weight
        self.feat_dim        = feat_dim

        # --- Text branch ---
        self.text_anchors = nn.Parameter(text_anchors.float().clone(), requires_grad=False)
        self.text_dim     = text_anchors.shape[-1]

        # Project text anchors into image feature space if dimensions differ.
        self.text_projection = (
            nn.Linear(self.text_dim, self.feat_dim, bias=False)
            if self.text_dim != self.feat_dim
            else nn.Identity()
        )

        # Learnable per-class offset to the frozen text anchors (std=0.005).
        self.learnable_prompt_shifts = nn.Parameter(
            torch.randn(num_classes, self.feat_dim) * 0.005
        )

        # --- Image branch ---
        self.pos_encoder = DynamicPositionalEncoding(self.feat_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.feat_dim,
            nhead=4,
            dim_feedforward=self.feat_dim // 4,
            dropout=dropout,
            batch_first=True,
        )
        self.spatial_transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.vis_adapter = nn.Sequential(
            nn.LayerNorm(self.feat_dim),
            nn.Linear(self.feat_dim, self.feat_dim // 8),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.feat_dim // 8, self.feat_dim),
        )

        # --- Semantic-guided attention (one scorer per class) ---
        self.attn_scorers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.feat_dim, self.feat_dim // 8),
                nn.Tanh(),
                nn.Dropout(dropout),
                nn.Linear(self.feat_dim // 8, 1),
            )
            for _ in range(num_classes)
        ])

        self.bag_norm_layer = nn.LayerNorm(self.feat_dim)

        # Fixed temperature and logit scale keep probability distributions
        # stable across folds without additional calibration.
        self.temperature = 2.5
        self.logit_scale = 3.5

        self.dropout    = nn.Dropout(dropout)
        self.focal_loss = FocalLoss(alpha=0.25, gamma=2.0)

    def forward(self, x_slices: torch.Tensor, label: torch.Tensor = None, **kwargs):
        """Forward pass for one patient bag.

        Args:
            x_slices: Slice feature tensor of shape (S, D) or (1, S, D).
            label: Optional ground-truth multi-hot tensor of shape (C,) or
                   (1, C) used to compute the training loss.

        Returns:
            Tuple of (logits, loss) where ``logits`` has shape (1, C) and
            ``loss`` is a scalar tensor (zero during inference).
        """
        if x_slices.dim() == 3:
            x_slices = x_slices.squeeze(0)

        x = x_slices.float()
        x = self.pos_encoder(x)
        x = self.spatial_transformer(x.unsqueeze(0)).squeeze(0)
        x = x + self.vis_adapter(x)
        x = self.dropout(x)

        x_norm = F.normalize(x, p=2, dim=-1)

        # Dynamic text anchors: project then add learnable per-class shift.
        projected_anchors    = self.text_projection(self.text_anchors)
        dynamic_text_anchors = projected_anchors + self.learnable_prompt_shifts
        txt_norm = F.normalize(dynamic_text_anchors, p=2, dim=-1)   # (C, D)

        # Cosine similarity between every slice and every class anchor.
        sim = torch.matmul(x_norm, txt_norm.T)  # (S, C)

        # Per-class bag aggregation with semantic-guided attention.
        bag_reprs = []
        for c in range(self.num_classes):
            score  = self.attn_scorers[c](x).squeeze(-1)       # (S,)
            guided = score + sim[:, c] * self.temperature

            if self.training:
                guided = guided + torch.randn_like(guided) * 0.05

            attn = F.softmax(guided, dim=0)
            bag  = (x * attn.unsqueeze(-1)).sum(dim=0)
            bag_reprs.append(bag)

        bag_reprs     = torch.stack(bag_reprs)         # (C, D)
        bag_reprs     = self.bag_norm_layer(bag_reprs)
        bag_repr_norm = F.normalize(bag_reprs, p=2, dim=-1)

        raw_logits = (
            torch.diag(torch.matmul(bag_repr_norm, txt_norm.T)) * self.logit_scale
        ).unsqueeze(0)                                 # (1, C)

        # Clinical logic gate: P_disease *= (1 - P_Normal).
        raw_probs        = torch.sigmoid(raw_logits)
        p_normal         = raw_probs[:, 0:1]
        p_diseases       = raw_probs[:, 1:]
        gated_p_diseases = p_diseases * (1.0 - p_normal)
        gated_probs      = torch.cat([p_normal, gated_p_diseases], dim=-1)

        eps         = 1e-6
        gated_probs = torch.clamp(gated_probs, eps, 1.0 - eps)
        logits      = torch.log(gated_probs / (1.0 - gated_probs))

        total_loss = torch.tensor(0.0, device=x.device)
        if label is not None:
            label_b = label.float()
            if label_b.dim() == 1:
                label_b = label_b.unsqueeze(0)

            cls_loss = self.focal_loss(logits, label_b)

            # Clinical consistency penalty: penalise co-occurrence of Normal
            # with pathological labels, and penalise absence of any disease
            # when the case is non-Normal.
            penalty1 = p_normal * torch.sum(p_diseases, dim=-1)
            penalty2 = (1 - p_normal) * torch.relu(
                0.3 - torch.max(p_diseases, dim=-1)[0]
            )
            clinical_penalty = penalty1 + 0.2 * penalty2

            total_loss = cls_loss + self.clinical_weight * clinical_penalty.mean()

        return logits, total_loss

    def build_optimizer(self, lr_base: float = 1e-4, weight_decay: float = 1e-2):
        """Construct an AdamW optimiser with per-module learning rate groups.

        Args:
            lr_base: Base learning rate applied to the attention scorers.
            weight_decay: L2 regularisation strength.

        Returns:
            Configured ``torch.optim.AdamW`` instance.
        """
        param_groups = [
            {"params": self.spatial_transformer.parameters(), "lr": lr_base * 0.5},
            {"params": self.vis_adapter.parameters(),         "lr": lr_base * 0.8},
            {"params": self.attn_scorers.parameters(),        "lr": lr_base * 1.2},
            {"params": [self.learnable_prompt_shifts],        "lr": lr_base * 0.1},
        ]
        if not isinstance(self.text_projection, nn.Identity):
            param_groups.append(
                {"params": self.text_projection.parameters(), "lr": lr_base * 0.5}
            )
        return torch.optim.AdamW(param_groups, weight_decay=weight_decay)
