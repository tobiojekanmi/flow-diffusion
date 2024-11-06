"""Label (class) embedding with optional CFG dropout."""
import torch
import torch.nn as nn


class LabelEmbedding(nn.Module):
    """
    Embeds integer class labels into a continuous vector.

    When ``dropout_prob > 0``, randomly replaces labels with an unconditional
    embedding during training (classifier-free guidance).

    An extra embedding at index ``num_classes`` is reserved for the
    unconditional / null token.
    """

    def __init__(self, num_classes: int, embed_dim: int, dropout_prob: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob
        # +1 for the unconditional (null) token
        self.embedding = nn.Embedding(num_classes + 1, embed_dim)

    def forward(self, labels: torch.Tensor, training: bool = False) -> torch.Tensor:
        """
        Args:
            labels:   (B,) integer class indices in [0, num_classes).
            training: If True, apply CFG dropout.

        Returns:
            (B, embed_dim) label embeddings.
        """
        if training and self.dropout_prob > 0:
            drop_mask = torch.rand(labels.shape, device=labels.device) < self.dropout_prob
            labels = torch.where(drop_mask, self.num_classes, labels)
        return self.embedding(labels)
