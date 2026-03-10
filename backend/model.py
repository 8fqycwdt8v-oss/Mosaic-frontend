"""
KernelMetricNetwork model definition and loading utilities.
This is the routing network that maps reaction fingerprints to expert domains.
"""
import os

import torch
import torch.nn as nn

from config import KERNEL_METRIC_CHECKPOINT, INPUT_DIM, NUM_CLASSES


class KernelMetricNetwork(nn.Module):
    """
    A small MLP that embeds reaction fingerprints into a latent space and
    classifies them into Voronoi expert domains.

    Architecture:
        Input (6144) → Linear(256) → BN → ReLU → Dropout
                      → Linear(128) → BN → ReLU → Dropout
                      → Linear(num_classes)
    """

    def __init__(self, input_dim: int = INPUT_DIM, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.batch_norm1 = nn.BatchNorm1d(256)
        self.batch_norm2 = nn.BatchNorm1d(128)

    def forward(self, x):
        x = self.dropout(self.batch_norm1(self.relu(self.fc1(x))))
        x = self.dropout(self.batch_norm2(self.relu(self.fc2(x))))
        x = self.fc3(x)
        return x

    def get_embeddings(self, x):
        """Extract 128-d embeddings (before the classification head)."""
        x = self.batch_norm1(self.relu(self.fc1(x)))
        x = self.batch_norm2(self.relu(self.fc2(x)))
        return x


def load_kernel_metric_network(
    checkpoint_path: str = KERNEL_METRIC_CHECKPOINT,
    input_dim: int = INPUT_DIM,
    num_classes: int = NUM_CLASSES,
    device: str = "cpu",
) -> KernelMetricNetwork:
    """
    Load a pre-trained KernelMetricNetwork from a checkpoint file.

    Args:
        checkpoint_path: Path to the .pt checkpoint file.
        input_dim: Fingerprint input dimension.
        num_classes: Number of Voronoi expert domains.
        device: Device to load the model onto.

    Returns:
        The loaded model in eval mode.
    """
    model = KernelMetricNetwork(input_dim, num_classes)
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
    else:
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. "
            "Please place the kernel metric network checkpoint file there."
        )
    model.to(device)
    model.eval()
    return model
