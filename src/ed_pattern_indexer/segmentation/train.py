"""Training, evaluation and figures for the segmentation models (needs the `seg` extra).

Commands: `edpi train-unet`, `edpi train-deeplab`. Same models, loss, data handling and metrics
for both; relative paths are taken from the current directory.

    edpi train-unet --data seg_N256_seed0.npz --gpu 0 --epochs 80 --run-name unet_e80 --save-figures
    edpi train-deeplab --data seg_N256_seed0.npz --gpu 0 --batch-size 16 --unet-ckpt unet_e80_best.pt
    edpi train-unet --data seg_N256_seed0.npz --eval-only unet_e80_best.pt --gpu -1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from .data import augment, load_dataset, to_gray
from .models import DeepLabV3R50, UNet, n_params, select_device


def resolve(p):
    return Path(p).expanduser()


# --------------------------------------------------------------------------- loss / metrics
def seg_loss(logits, target):
    """BCE + soft Dice (equal weight)."""
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


@torch.no_grad()
def predict(model, x, device, amp, batch=8):
    """Foreground probabilities for a CPU tensor (N, 1, H, W); returns a CPU float tensor."""
    model.eval()
    out = []
    for b in range(0, len(x), batch):
        with torch.autocast(device.type, enabled=amp):
            out.append(torch.sigmoid(model(x[b:b + batch].to(device)).float()).cpu())
    return torch.cat(out)


@torch.no_grad()
def evaluate(model, X, Y, idx, device, amp, threshold=0.5):
    """Loss and pixel metrics accumulated over the whole index set."""
    model.eval()
    logit_thr = float(np.log(threshold / (1 - threshold)))
    tp = fp = fn = 0.0
    loss = 0.0
    for b in range(0, len(idx), 8):
        j = idx[b:b + 8]
        x, y = X[j].to(device), Y[j].to(device)
        with torch.autocast(device.type, enabled=amp):
            logits = model(x)
        loss += seg_loss(logits, y).item() * len(j)
        pred = logits.float() > logit_thr
        tp += (pred & (y > 0.5)).sum().item()
        fp += (pred & (y < 0.5)).sum().item()
        fn += (~pred & (y > 0.5)).sum().item()
    eps = 1e-9
    return dict(loss=loss / len(idx), dice=2 * tp / (2 * tp + fp + fn + eps), iou=tp / (tp + fp + fn + eps),
                precision=tp / (tp + fp + eps), recall=tp / (tp + fn + eps))


def blob_metrics(pred_masks, gt_masks):
    """Blob-level recall/precision: a blob counts as found/correct if it overlaps the other mask."""
    gt_tot = gt_hit = pr_tot = pr_ok = 0
    for p, g in zip(pred_masks, gt_masks):
        gl, gn = ndimage.label(g)
        pl, pn = ndimage.label(p)
        gt_tot += gn
        pr_tot += pn
        gt_hit += len(np.setdiff1d(np.unique(gl[p]), [0]))
        pr_ok += len(np.setdiff1d(np.unique(pl[g]), [0]))
    return dict(gt_blobs=gt_tot, found=gt_hit, recall=gt_hit / max(gt_tot, 1),
                pred_blobs=pr_tot, correct=pr_ok, precision=pr_ok / max(pr_tot, 1))


# --------------------------------------------------------------------------- training
def train_unet(model, X, Y, train_idx, val_idx, args, device, amp, ckpt_path, config):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = int(np.ceil(len(train_idx) / args.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=amp)
    rng = np.random.default_rng(args.seed)
    history, best = [], -1.0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        order = rng.permutation(train_idx)
        for b in range(0, len(order), args.batch_size):
            j = np.sort(order[b:b + args.batch_size])
            x, y = X[j].to(device), Y[j].to(device)
            if not args.no_augment:
                x, y = augment(x, y)
            with torch.autocast(device.type, enabled=amp):
                loss = seg_loss(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item() * len(j)
        val = evaluate(model, X, Y, val_idx, device, amp, args.threshold)
        history.append(dict(epoch=epoch, train_loss=run / len(train_idx), **{f"val_{k}": v for k, v in val.items()}))
        flag = ""
        if val["dice"] > best:
            best = val["dice"]
            flag = " *"
            torch.save(dict(model=model.state_dict(), config=config, epoch=epoch, val=val), ckpt_path)
        print(f"epoch {epoch:3d}/{args.epochs} | train {run / len(train_idx):.4f} | val {val['loss']:.4f} | "
              f"dice {val['dice']:.4f} iou {val['iou']:.4f} | {time.time() - t0:.0f}s{flag}", flush=True)
    return history, best


# --------------------------------------------------------------------------- figures
def save_figures(args, out_dir, history, model, device, amp, images, Y, val_idx, P_val, G_val, max_counts, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from PIL import Image

    def show_gray(ax, counts, title=""):
        ax.imshow(np.maximum(counts, 1), cmap="gray", interpolation="nearest",
                  norm=LogNorm(vmin=1, vmax=max(np.percentile(counts, 99.9), 10), clip=True))
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    written = []
    size = 4.5
    if history:
        h = {k: [r[k] for r in history] for k in history[0]}
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        axes[0].plot(h["epoch"], h["train_loss"], label="train")
        axes[0].plot(h["epoch"], h["val_loss"], label="val")
        axes[0].set_xlabel("epoch"); axes[0].set_ylabel("BCE + Dice loss"); axes[0].set_yscale("log"); axes[0].legend()
        for k, style in (("val_dice", "-"), ("val_iou", "-"), ("val_precision", ":"), ("val_recall", ":")):
            axes[1].plot(h["epoch"], h[k], style, label=k[4:])
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation metric"); axes[1].set_ylim(0, 1); axes[1].legend()
        fig.tight_layout()
        written.append(out_dir / f"{args.run_name}_curves.png")
        fig.savefig(written[-1], dpi=100); plt.close(fig)

    n_show = min(3, len(val_idx))
    pick = np.sort(np.random.default_rng(1).choice(len(val_idx), n_show, replace=False))
    fig, axes = plt.subplots(n_show, 3, figsize=(3 * size, n_show * (size + 0.3)), squeeze=False)
    for row, k in zip(axes, pick):
        i = val_idx[k]
        g, p = G_val[k], P_val[k]
        show_gray(row[0], images[i], f"validation image #{i}")
        row[1].imshow(g, cmap="gray", interpolation="nearest"); row[1].set_title("ground-truth mask", fontsize=9)
        rgb = np.zeros((*g.shape, 3)); rgb[g & p] = 1; rgb[p & ~g] = (1, 0.2, 0.2); rgb[g & ~p] = (0.2, 0.5, 1)
        row[2].imshow(rgb, interpolation="nearest")
        row[2].set_title("prediction: white = correct, red = false positive, blue = missed", fontsize=9)
        for ax in row[1:]:
            ax.axis("off")
    fig.tight_layout()
    written.append(out_dir / f"{args.run_name}_val.png")
    fig.savefig(written[-1], dpi=80); plt.close(fig)

    raw_dir = resolve(args.raw_dir) if args.raw_dir else None
    files = sorted(raw_dir.glob("*.tif*")) if raw_dir and raw_dir.is_dir() else []
    if files and args.n_exp_frames > 0:
        n_exp = min(args.n_exp_frames, len(files))
        pick = np.sort(np.random.default_rng(2).choice(len(files), n_exp, replace=False))
        raw = np.stack([np.asarray(Image.open(files[i]), dtype=np.float32) for i in pick])
        prob = predict(model, torch.from_numpy(to_gray(raw, max_counts))[:, None], device, amp)[:, 0].numpy()
        fig, axes = plt.subplots(n_exp, 3, figsize=(3 * size, n_exp * (size + 0.3)), squeeze=False)
        for row, i, im, pr in zip(axes, pick, raw, prob):
            m = pr > threshold
            show_gray(row[0], im, f"experiment [{i}] {files[i].stem}")
            row[1].imshow(pr, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            row[1].set_title("predicted probability", fontsize=9); row[1].axis("off")
            show_gray(row[2], im, f"predicted mask: {ndimage.label(m)[1]} blobs")
            if m.any():
                row[2].contour(m, levels=[0.5], colors="red", linewidths=0.6)
        fig.tight_layout()
        written.append(out_dir / f"{args.run_name}_experimental.png")
        fig.savefig(written[-1], dpi=80); plt.close(fig)
    elif raw_dir:
        print(f"no experimental frames found in {raw_dir}; skipping that figure")
    return written


# --------------------------------------------------------------------------- training
def train_deeplab(model, X, Y, train_idx, val_idx, args, device, amp, ckpt_path, config):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_idx) // args.batch_size       # incomplete last batch is dropped
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch,
                                                pct_start=0.1, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(enabled=amp)
    rng = np.random.default_rng(args.seed)
    history, best = [], -1.0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        run, seen = 0.0, 0
        order = rng.permutation(train_idx)
        # BatchNorm in the ASPP image-pooling branch needs more than one image per batch
        for b in range(0, steps_per_epoch * args.batch_size, args.batch_size):
            j = np.sort(order[b:b + args.batch_size])
            x, y = X[j].to(device), Y[j].to(device)
            if not args.no_augment:
                x, y = augment(x, y)
            with torch.autocast(device.type, enabled=amp):
                main, aux = model(x)
                loss_main = seg_loss(main, y)
                loss = loss_main + args.aux_weight * seg_loss(aux, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss_main.item() * len(j)
            seen += len(j)
        val = evaluate(model, X, Y, val_idx, device, amp, args.threshold)
        history.append(dict(epoch=epoch, train_loss=run / seen, **{f"val_{k}": v for k, v in val.items()}))
        flag = ""
        if val["dice"] > best:
            best = val["dice"]
            flag = " *"
            torch.save(dict(model=model.state_dict(), config=config, epoch=epoch, val=val), ckpt_path)
        print(f"epoch {epoch:3d}/{args.epochs} | train {run / seen:.4f} | val {val['loss']:.4f} | "
              f"dice {val['dice']:.4f} iou {val['iou']:.4f} | {time.time() - t0:.0f}s{flag}", flush=True)
    return history, best


# --------------------------------------------------------------------------- comparison
def compare_with_unet(unet_ckpt, rows, X, Y, val_idx, G_val, device, amp, threshold):
    """Re-evaluate a U-Net checkpoint from `edpi train-unet` on the same validation split and print a table."""
    if unet_ckpt and unet_ckpt.is_file():
        u = torch.load(unet_ckpt, map_location=device)
        unet = UNet(base=u["config"]["base"], depth=u["config"]["depth"]).to(device)
        unet.load_state_dict(u["model"])
        uval = evaluate(unet, X, Y, val_idx, device, amp, threshold)
        ub = blob_metrics((predict(unet, X[val_idx], device, amp) > threshold)[:, 0].numpy(), G_val)
        rows[f"U-Net (base {u['config']['base']})"] = dict(
            params_M=n_params(unet), **uval, blob_recall=ub["recall"], blob_precision=ub["precision"])
    elif unet_ckpt:
        print(f"U-Net checkpoint not found ({unet_ckpt}); comparison shows this model only")
    cols = ["params_M", "dice", "iou", "precision", "recall", "blob_recall", "blob_precision"]
    print(f"{'model':<20s}" + "".join(f"{c:>16s}" for c in cols))
    for name, r in rows.items():
        print(f"{name:<20s}" + "".join(f"{r[c]:>16.2f}" if c == "params_M" else f"{r[c]:>16.4f}" for c in cols))


# --------------------------------------------------------------------------- CLI: U-Net
def parse_args_unet(argv=None):
    p = argparse.ArgumentParser(prog="edpi train-unet",
                                description="Train a U-Net to segment diffraction spots (+ direct beam).",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("data and output")
    g.add_argument("--data", required=True, help="image-mask .npz dataset (from `edpi simulate-dataset`)")
    g.add_argument("--raw-dir", default="", help="folder of experimental TIFF frames for the figure (optional)")
    g.add_argument("--out-dir", default="", help="output directory; empty = directory of --data")
    g.add_argument("--run-name", default="unet", help="prefix for output files")
    g = p.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=40, help="training epochs")
    g.add_argument("--batch-size", type=int, default=4, help="images per training step")
    g.add_argument("--lr", type=float, default=1e-3, help="peak learning rate (one-cycle cosine schedule)")
    g.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    g.add_argument("--val-fraction", type=float, default=0.2, help="fraction of pairs held out for validation")
    g.add_argument("--seed", type=int, default=0, help="seed for the split, shuffling and initialisation")
    g.add_argument("--no-augment", action="store_true", help="disable random flips / 90° rotations")
    g.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    g = p.add_argument_group("model")
    g.add_argument("--base-channels", type=int, default=16, help="channels in the first U-Net level (doubled per level)")
    g.add_argument("--depth", type=int, default=4, help="number of down/up-sampling levels")
    g.add_argument("--max-counts", type=float, default=1e5, help="log-stretch scale for the input normalisation")
    g.add_argument("--threshold", type=float, default=0.5, help="probability threshold for the binary mask")
    g = p.add_argument_group("device and mode")
    g.add_argument("--gpu", type=int, default=0, help="CUDA device index; -1 = CPU")
    g.add_argument("--eval-only", metavar="CKPT", default=None, help="skip training; evaluate this checkpoint")
    g.add_argument("--save-figures", action="store_true", help="write curves / validation / experimental PNGs")
    g.add_argument("--n-exp-frames", type=int, default=4, help="experimental frames shown in the figure")
    args = p.parse_args(argv)
    if not 0 < args.val_fraction < 1:
        p.error("--val-fraction must be between 0 and 1")
    if not 0 < args.threshold < 1:
        p.error("--threshold must be between 0 and 1")
    return args


def main_unet(argv=None):
    args = parse_args_unet(argv)
    device = select_device(args.gpu)
    amp = device.type == "cuda" and not args.no_amp
    data_path = resolve(args.data)
    if not data_path.is_file():
        sys.exit(f"error: dataset not found: {data_path}")
    out_dir = resolve(args.out_dir) if args.out_dir else data_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.run_name}_best.pt"
    hist_path = out_dir / f"{args.run_name}_history.json"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print("config:", json.dumps(vars(args)))
    print("device:", device, f"({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "",
          "| mixed precision:", amp)

    # model settings come from the checkpoint in --eval-only mode
    ckpt = None
    base, depth, max_counts, threshold = args.base_channels, args.depth, args.max_counts, args.threshold
    if args.eval_only:
        ckpt_path = resolve(args.eval_only)
        if not ckpt_path.is_file():
            sys.exit(f"error: checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        c = ckpt["config"]
        base, depth = c.get("base", base), c.get("depth", depth)
        max_counts, threshold = c.get("max_counts", max_counts), c.get("threshold", threshold)
        print(f"evaluating {ckpt_path} (epoch {ckpt.get('epoch')}, base {base}, depth {depth})")

    images, X, Y, train_idx, val_idx = load_dataset(data_path, max_counts, args.val_fraction, args.seed)
    print(f"{len(X)} pairs -> {len(train_idx)} train / {len(val_idx)} val | foreground fraction {Y.mean():.3%}")

    model = UNet(base=base, depth=depth).to(device)
    print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    history = []
    if ckpt is None:
        config = dict(base=base, depth=depth, max_counts=max_counts, threshold=threshold, seed=args.seed,
                      args=vars(args))
        history, best = train_unet(model, X, Y, train_idx, val_idx, args, device, amp, ckpt_path, config)
        hist_path.write_text(json.dumps(history, indent=1))
        print(f"best val Dice {best:.4f} -> {ckpt_path}\nhistory -> {hist_path}")
        ckpt = torch.load(ckpt_path, map_location=device)

    model.load_state_dict(ckpt["model"])
    val = evaluate(model, X, Y, val_idx, device, amp, threshold)
    if "val" in ckpt and abs(val["dice"] - ckpt["val"]["dice"]) > 1e-3:
        print(f"warning: Dice {val['dice']:.4f} differs from the value stored in the checkpoint "
              f"({ckpt['val']['dice']:.4f}); different dataset, split or device?")
    print(f"best epoch {ckpt.get('epoch')} | pixel metrics on {len(val_idx)} validation images:")
    print("  " + " | ".join(f"{k} {v:.4f}" for k, v in val.items()))

    P_val = (predict(model, X[val_idx], device, amp) > threshold)[:, 0].numpy()
    G_val = Y[val_idx][:, 0].numpy() > 0.5
    b = blob_metrics(P_val, G_val)
    print(f"blob level: recall {b['found']}/{b['gt_blobs']} = {b['recall']:.3f} | "
          f"precision {b['correct']}/{b['pred_blobs']} = {b['precision']:.3f}")

    if args.save_figures:
        for f in save_figures(args, out_dir, history, model, device, amp, images, Y, val_idx,
                              P_val, G_val, max_counts, threshold):
            print("figure ->", f)



# --------------------------------------------------------------------------- CLI: DeepLabV3
def parse_args_deeplab(argv=None):
    p = argparse.ArgumentParser(prog="edpi train-deeplab",
                                description="Train DeepLabV3-ResNet50 (from scratch) to segment diffraction spots.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("data and output")
    g.add_argument("--data", required=True, help="image-mask .npz dataset (from `edpi simulate-dataset`)")
    g.add_argument("--raw-dir", default="", help="folder of experimental TIFF frames for the figure (optional)")
    g.add_argument("--out-dir", default="", help="output directory; empty = directory of --data")
    g.add_argument("--run-name", default="deeplabv3_r50", help="prefix for output files")
    g.add_argument("--limit", type=int, default=0, help="use only the first N pairs (0 = all); for quick tests")
    g = p.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=40, help="training epochs")
    g.add_argument("--batch-size", type=int, default=4, help="images per training step (at least 2)")
    g.add_argument("--lr", type=float, default=1e-3, help="peak learning rate (one-cycle cosine schedule)")
    g.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay")
    g.add_argument("--aux-weight", type=float, default=0.4, help="weight of DeepLab's auxiliary loss")
    g.add_argument("--val-fraction", type=float, default=0.2, help="fraction of pairs held out for validation")
    g.add_argument("--seed", type=int, default=0, help="seed for the split, shuffling and initialisation")
    g.add_argument("--no-augment", action="store_true", help="disable random flips / 90° rotations")
    g.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    g = p.add_argument_group("model")
    g.add_argument("--max-counts", type=float, default=1e5, help="log-stretch scale for the input normalisation")
    g.add_argument("--threshold", type=float, default=0.5, help="probability threshold for the binary mask")
    g = p.add_argument_group("device and mode")
    g.add_argument("--gpu", type=int, default=0, help="CUDA device index; -1 = CPU")
    g.add_argument("--eval-only", metavar="CKPT", default=None, help="skip training; evaluate this checkpoint")
    g.add_argument("--unet-ckpt", default="",
                   help="U-Net checkpoint for the comparison table; empty string disables it")
    g.add_argument("--save-figures", action="store_true", help="write curves / validation / experimental PNGs")
    g.add_argument("--n-exp-frames", type=int, default=4, help="experimental frames shown in the figure")
    args = p.parse_args(argv)
    if not 0 < args.val_fraction < 1:
        p.error("--val-fraction must be between 0 and 1")
    if not 0 < args.threshold < 1:
        p.error("--threshold must be between 0 and 1")
    if args.batch_size < 2:
        p.error("--batch-size must be at least 2 (DeepLabV3's image-pooling BatchNorm fails on a single image)")
    return args


def main_deeplab(argv=None):
    args = parse_args_deeplab(argv)
    device = select_device(args.gpu)
    amp = device.type == "cuda" and not args.no_amp
    data_path = resolve(args.data)
    if not data_path.is_file():
        sys.exit(f"error: dataset not found: {data_path}")
    out_dir = resolve(args.out_dir) if args.out_dir else data_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.run_name}_best.pt"
    hist_path = out_dir / f"{args.run_name}_history.json"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print("config:", json.dumps(vars(args)))
    print("device:", device, f"({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "",
          "| mixed precision:", amp)

    # input normalisation and threshold come from the checkpoint in --eval-only mode
    ckpt = None
    max_counts, threshold = args.max_counts, args.threshold
    if args.eval_only:
        ckpt_path = resolve(args.eval_only)
        if not ckpt_path.is_file():
            sys.exit(f"error: checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        c = ckpt["config"]
        if c.get("arch", "deeplabv3_resnet50") != "deeplabv3_resnet50":
            sys.exit(f"error: {ckpt_path} is not a DeepLabV3-ResNet50 checkpoint (arch = {c.get('arch')})")
        max_counts, threshold = c.get("max_counts", max_counts), c.get("threshold", threshold)
        print(f"evaluating {ckpt_path} (epoch {ckpt.get('epoch')})")

    images, X, Y, train_idx, val_idx = load_dataset(data_path, max_counts, args.val_fraction, args.seed)
    if args.limit > 0:
        train_idx, val_idx = train_idx[train_idx < args.limit], val_idx[val_idx < args.limit]
        if len(val_idx) == 0 or len(train_idx) < args.batch_size:
            sys.exit(f"error: --limit {args.limit} leaves {len(train_idx)} train / {len(val_idx)} val pairs; increase it")
    n_used = len(train_idx) + len(val_idx)
    fg = Y[np.concatenate([train_idx, val_idx])].mean()
    print(f"{n_used} pairs -> {len(train_idx)} train / {len(val_idx)} val | foreground fraction {fg:.3%}")
    if len(train_idx) < args.batch_size:
        sys.exit(f"error: --batch-size {args.batch_size} is larger than the {len(train_idx)} training pairs")

    model = DeepLabV3R50().to(device)
    print(f"DeepLabV3-ResNet50 parameters: {n_params(model):.1f} M")

    history = []
    if ckpt is None:
        config = dict(arch="deeplabv3_resnet50", max_counts=max_counts, threshold=threshold, seed=args.seed,
                      args=vars(args))
        history, best = train_deeplab(model, X, Y, train_idx, val_idx, args, device, amp, ckpt_path, config)
        hist_path.write_text(json.dumps(history, indent=1))
        print(f"best val Dice {best:.4f} -> {ckpt_path}\nhistory -> {hist_path}")
        ckpt = torch.load(ckpt_path, map_location=device)

    model.load_state_dict(ckpt["model"])
    val = evaluate(model, X, Y, val_idx, device, amp, threshold)
    if "val" in ckpt and abs(val["dice"] - ckpt["val"]["dice"]) > 1e-3:
        print(f"warning: Dice {val['dice']:.4f} differs from the value stored in the checkpoint "
              f"({ckpt['val']['dice']:.4f}); different dataset, split or device?")
    print(f"best epoch {ckpt.get('epoch')} | pixel metrics on {len(val_idx)} validation images:")
    print("  " + " | ".join(f"{k} {v:.4f}" for k, v in val.items()))

    P_val = (predict(model, X[val_idx], device, amp) > threshold)[:, 0].numpy()
    G_val = Y[val_idx][:, 0].numpy() > 0.5
    b = blob_metrics(P_val, G_val)
    print(f"blob level: recall {b['found']}/{b['gt_blobs']} = {b['recall']:.3f} | "
          f"precision {b['correct']}/{b['pred_blobs']} = {b['precision']:.3f}")

    rows = {"DeepLabV3-ResNet50": dict(params_M=n_params(model), **val,
                                       blob_recall=b["recall"], blob_precision=b["precision"])}
    compare_with_unet(resolve(args.unet_ckpt) if args.unet_ckpt else None, rows, X, Y, val_idx, G_val,
                      device, amp, threshold)

    if args.save_figures:
        for f in save_figures(args, out_dir, history, model, device, amp, images, Y, val_idx,
                              P_val, G_val, max_counts, threshold):
            print("figure ->", f)
