import os, random, time
import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


@torch.no_grad()
def inference_time_ms(model, device, img_size=224, n=100, warmup=20):
    """Tek goruntu (batch=1) icin ortalama inference suresi (ms). GPU tipini raporla!"""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        model(x)
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1000


def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
