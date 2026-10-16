"""Neural network architectures for hybrid feature classification.

Implements the Multilayer Perceptron (MLP) architecture from Ghasemi et al. (2025):
- 5 Dense layers (1024, 512, 256, 64, num_classes)
- 4 Batch Normalization layers
- Dropout rate 0.3
- ReLU activations
- Softmax / CrossEntropyLoss output
"""

from typing import List, Optional
import torch
import torch.nn as nn


class HybridMLP(nn.Module):
    """Multilayer Perceptron classifier matching Ghasemi et al. (2025) Table 4 / Figure 7."""

    def __init__(
        self,
        input_dim: int = 21265,
        num_classes: int = 2,
        dropout_rate: float = 0.3,
        hidden_dims: Optional[List[int]] = None,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [1024, 512, 256, 64]

        layers: List[nn.Module] = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(p=dropout_rate))
            layers.append(nn.ReLU(inplace=True))
            prev_dim = hidden_dim

        # Final classification layer
        layers.append(nn.Linear(prev_dim, num_classes))

        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the MLP. Returns unnormalized logits."""
        return self.classifier(x)
