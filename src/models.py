import torch.nn as nn
import timm

# Model names used in the report -> timm names
TIMM_NAMES = {
    "resnet18": "resnet18",                # scratch lower bound (or pretrained)
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "deit_small": "deit_small_patch16_224",
    "vit_base": "vit_base_patch16_224",
    "mobilenetv3": "mobilenetv3_large_100",  # for the distillation extension
}


class SmallCNN(nn.Module):
    """Small CNN trained from scratch (lower-bound baseline)."""
    def __init__(self, num_classes=102):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                                 nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128),
                                      block(128, 256), block(256, 256),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(256, num_classes)

    def get_classifier(self):
        return self.fc

    def forward(self, x):
        return self.fc(self.features(x))


def build_model(name, num_classes=102, mode="finetune"):
    """mode: scratch | linear (frozen backbone) | finetune"""
    if name == "small_cnn":
        model = SmallCNN(num_classes)
    else:
        model = timm.create_model(TIMM_NAMES[name], pretrained=(mode != "scratch"),
                                  num_classes=num_classes)
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    head = [p for p in model.parameters() if id(p) in head_ids]
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    if mode == "linear":
        for p in backbone:
            p.requires_grad = False
    return model, head, backbone
