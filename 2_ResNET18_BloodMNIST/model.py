import torch.nn as nn
from torchvision.models import resnet18


class ResNet18(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.0):
        super().__init__()

        dropout = float(dropout)
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        base_model = resnet18(weights=None)

        # Adapt the first convolution to the input data
        base_model.conv1 = nn.Conv2d(
            in_channels,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )

        # Remove max pooling for small input images
        base_model.maxpool = nn.Identity()

        # Adapt the classification head to the number of classes
        in_features = base_model.fc.in_features
        if dropout > 0.0:
            base_model.fc = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, num_classes),
            )
        else:
            base_model.fc = nn.Linear(in_features, num_classes)

        self.model = base_model

    def forward(self, x):
        return self.model(x)
