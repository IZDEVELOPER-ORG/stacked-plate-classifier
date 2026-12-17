from torchvision import models
import torch.nn as nn


def get_model(model_type: str) -> nn.Module:
    model_type = model_type.lower()

    if model_type == "mobilenet_v2":
        model = models.mobilenet_v2(weights=None)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, 1)

    elif model_type == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        num_ftrs = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(num_ftrs, 1)

    elif model_type == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, 1)

    elif model_type == "efficientnet_b2":
        model = models.efficientnet_b2(weights=None)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, 1)

    elif model_type == "efficientnet_v2_s":
        model = models.efficientnet_v2_s(weights=None)
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, 1)

    elif model_type == "resnet18":
        model = models.resnet18(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 1)

    elif model_type == "resnet34":
        model = models.resnet34(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 1)

    elif model_type == "resnet50":
        model = models.resnet50(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 1)

    elif model_type == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
        num_ftrs = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(num_ftrs, 1)
        
    # --- Transformers ---
    elif model_type == "swin_t":
        model = models.swin_t(weights=None)
        num_ftrs =model.head.in_features
        model.head = nn.Linear(num_ftrs, 1)

    else:
        raise ValueError(
            f"Unsupported MODEL_TYPE: {model_type}. "
            f"Available options: 'mobilenet_v2', 'mobilenet_v3_large', 'efficientnet_b0', 'efficientnet_b2', 'efficientnet_v2_s', "
            f"'resnet18', 'resnet34', 'resnet50', 'convnext_tiny', 'swin_t'"
        )

    return model