"""Example usage (Colab):
!python -m src.train --model resnet50 --mode finetune --aug standard --epochs 25 --seed 0 --name r50_ft_std_s0
The test set is evaluated ONLY once, with --final_test, on the best validation checkpoint.
"""
import argparse, csv, os, time, json
import torch, torch.nn as nn
from torchvision.transforms import v2
from tqdm import tqdm

from src.data import get_loaders
from src.models import build_model
from src.evaluate import predict, compute_metrics
from src.utils import set_seed, count_params, inference_time_ms, gpu_name


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50")
    p.add_argument("--mode", default="finetune", choices=["scratch", "linear", "finetune"])
    p.add_argument("--aug", default="standard", choices=["none", "standard", "strong"])
    p.add_argument("--mixup", action="store_true", help="Mixup/CutMix (strong augmentation ablation)")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--lr_backbone", type=float, default=1e-4)  # backbone < head (justify this choice in the report)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shots", type=int, default=None)
    p.add_argument("--data_root", default="/content/data")
    p.add_argument("--out_dir", default="runs")  # Colab'da Drive altina yonlendir
    p.add_argument("--name", required=True)
    p.add_argument("--final_test", action="store_true")
    return p.parse_args()


def main():
    a = get_args()
    set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(a.out_dir, a.name); os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=2)

    tr, va, te = get_loaders(a.data_root, a.aug, bs=a.bs, shots=a.shots, seed=a.seed)
    model, head, backbone = build_model(a.model, mode=a.mode)
    model.to(dev)

    groups = [{"params": head, "lr": a.lr_head}]
    if a.mode != "linear":
        # when training from scratch, the backbone uses the same (higher) lr as the head
        groups.append({"params": backbone, "lr": a.lr_head if a.mode == "scratch" else a.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=a.epochs * len(tr))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    crit = nn.CrossEntropyLoss()
    mix = v2.RandomChoice([v2.MixUp(num_classes=102), v2.CutMix(num_classes=102)]) if a.mixup else None

    start, best, hist = 0, -1.0, []
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):  # resume after Colab disconnects
        ck = torch.load(last, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); start, best = ck["epoch"] + 1, ck["best"]
        print(f"Resumed from epoch {start}")

    log = os.path.join(out, "log.csv")
    if start == 0:
        with open(log, "w") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_top1", "val_top5", "time_s"])

    t_train = 0.0
    for ep in range(start, a.epochs):
        t0 = time.time(); model.train(); tl = tc = n = 0
        for x, y in tqdm(tr, desc=f"ep{ep}", leave=False):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if mix: x, y = mix(x, y)
            with torch.autocast("cuda", enabled=dev.type == "cuda"):
                logits = model(x); loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            yh = y.argmax(1) if y.ndim > 1 else y
            tl += loss.item() * len(x); tc += (logits.argmax(1) == yh).sum().item(); n += len(x)
        lg, yv = predict(model, va, dev)
        vloss = nn.functional.cross_entropy(lg, yv).item(); m = compute_metrics(lg, yv)
        dt = time.time() - t0; t_train += dt
        with open(log, "a") as f:
            csv.writer(f).writerow([ep, tl / n, tc / n, vloss, m["top1"], m["top5"], dt])
        print(f"ep{ep} loss {tl/n:.3f} acc {tc/n:.3f} | val loss {vloss:.3f} top1 {m['top1']:.3f}")
        if m["top1"] > best:
            best = m["top1"]; torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "best": best}, last)

    summary = {"name": a.name, "params_M": count_params(model) / 1e6,
               "trainable_M": count_params(model, True) / 1e6, "train_time_s": t_train,
               "infer_ms": inference_time_ms(model, dev) if dev.type == "cuda" else None,
               "gpu": gpu_name(), "best_val_top1": best}
    if a.final_test:  # test set: only once, with the best validation checkpoint
        model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=dev))
        lg, yt = predict(model, te, dev); m = compute_metrics(lg, yt)
        summary.update({"test_top1": m["top1"], "test_top5": m["top5"], "test_macro_f1": m["macro_f1"]})
        torch.save({"logits": lg, "y": yt}, os.path.join(out, "test_logits.pt"))
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(summary)


if __name__ == "__main__":
    main()
