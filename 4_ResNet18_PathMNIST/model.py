import torch.nn as nn
from torchvision.models import resnet18


class ResNet18(nn.Module):
    """Adapted ResNet-18 variant for classification."""
    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.0):
        super().__init__()

        dropout = float(dropout)

        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        # ResNet-18 base model without pretrained weights
        base_model = resnet18(weights=None)

        # Adapt the first convolution for small input images
        base_model.conv1 = nn.Conv2d(
            in_channels,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        # Removes the initial max pooling to reduce information loss
        base_model.maxpool = nn.Identity()

        in_features = base_model.fc.in_features

        # Optionally adds a dropout layer to the classification head
        if dropout > 0.0:
            base_model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            base_model.fc = nn.Linear(in_features, num_classes)

        self.model = base_model

    def forward(self, x):
        """Computes the model output for input x."""
        return self.model(x)
