import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    return torch.cat(logits), torch.cat(ys)


def compute_metrics(logits, y, num_classes=102):
    top5 = logits.topk(5, dim=1).indices
    pred = top5[:, 0]
    per_class = np.array([(pred[y == c] == c).float().mean().item() if (y == c).any() else np.nan
                          for c in range(num_classes)])
    return {
        "top1": (pred == y).float().mean().item(),
        "top5": (top5 == y[:, None]).any(1).float().mean().item(),
        "macro_f1": f1_score(y.numpy(), pred.numpy(), average="macro"),
        "per_class_acc": per_class,
    }


def most_confused_pairs(logits, y, k=10, num_classes=102):
    cm = confusion_matrix(y.numpy(), logits.argmax(1).numpy(), labels=range(num_classes))
    np.fill_diagonal(cm, 0)
    flat = np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:k], cm.shape))[0]
    return [(int(a), int(b), int(cm[a, b])) for a, b in flat]  # (true class, predicted class, count)
