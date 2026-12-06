"""Generate publication-quality visualizations from existing Run 2 metrics and saved images.

Does NOT perform any model training or neural-network inference.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
IMAGES_DIR = PROJECT_ROOT / "results" / "images"
CONFIGS_DIR = PROJECT_ROOT / "configs"
OUT_DIR = PROJECT_ROOT / "results" / "visualizations"


def setup_style() -> None:
    """Configure consistent publication matplotlib styling."""
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 200,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def plot_training_losses_and_lr(df: pd.DataFrame) -> Path:
    """Figure 1: Generator/discriminator losses, loss components, and LR schedule."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    epochs = df["epoch"]

    # (a) Total Generator Loss
    ax = axes[0, 0]
    ax.plot(epochs, df["generator_loss"], marker="o", lw=2, color="#1f77b4", label="Total G loss")
    ax.axvline(10, color="gray", ls="--", lw=1, alpha=0.8, label="StepLR decay (epoch 10)")
    ax.axvline(18, color="#2ca02c", ls=":", lw=1.5, label="Best epoch (18)")
    ax.set_title("Generator Total Loss (Run 2)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)

    # (b) Discriminator Loss
    ax = axes[0, 1]
    ax.plot(epochs, df["discriminator_loss"], marker="s", lw=2, color="#d62728", label="Discriminator BCE loss")
    ax.axvline(10, color="gray", ls="--", lw=1, alpha=0.8, label="StepLR decay (epoch 10)")
    ax.axvline(18, color="#2ca02c", ls=":", lw=1.5, label="Best epoch (18)")
    ax.set_title("Discriminator Loss (Run 2)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=8)

    # (c) Weighted Generator Loss Contributions
    ax = axes[1, 0]
    w_content = 0.006 * df["content_loss"]
    w_adv = 0.001 * df["adversarial_loss"]
    w_pixel = 0.1 * df["pixel_loss"]
    ax.plot(epochs, w_pixel, marker="^", lw=1.8, color="#ff7f0e", label="0.1 * L1 pixel loss")
    ax.plot(epochs, w_content, marker="o", lw=1.8, color="#9467bd", label="0.006 * VGG19 content loss")
    ax.plot(epochs, w_adv, marker="d", lw=1.8, color="#17becf", label="0.001 * Adversarial loss")
    ax.set_title("Weighted Generator Loss Components")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Contribution")
    ax.legend(fontsize=8)

    # (d) Learning Rate Evolution
    ax = axes[1, 1]
    ax.step(epochs, df["generator_lr"], where="post", lw=2.2, color="#1f77b4", label="Generator LR (1e-4 -> 1e-5)")
    ax.step(
        epochs,
        df["discriminator_lr"],
        where="post",
        lw=2.2,
        color="#d62728",
        label="Discriminator LR (5e-5 -> 5e-6)",
    )
    ax.set_yscale("log")
    ax.set_title("StepLR Schedule Evolution (step_size=10, gamma=0.1)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate (log scale)")
    ax.legend(fontsize=8)

    fig.suptitle("SRGAN x4 (Run 2) — Training Losses & Learning-Rate Schedule", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = OUT_DIR / "fig1_training_losses_and_lr.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_validation_metrics(df_val: pd.DataFrame) -> Path:
    """Figure 2: Validation PSNR, SSIM, and LPIPS with Epoch 18 selection highlight."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    epochs = df_val["epoch"]
    best_idx = int(df_val["val_lpips"].idxmin())
    best_ep = int(df_val.loc[best_idx, "epoch"])
    best_lpips = float(df_val.loc[best_idx, "val_lpips"])
    best_psnr = float(df_val.loc[best_idx, "val_psnr"])
    best_ssim = float(df_val.loc[best_idx, "val_ssim"])

    specs = [
        ("val_psnr", "Validation PSNR (dB)", "PSNR (dB) [higher=better]", "#1f77b4", best_psnr),
        ("val_ssim", "Validation SSIM", "SSIM [higher=better]", "#2ca02c", best_ssim),
        ("val_lpips", "Validation LPIPS (Selection Metric)", "LPIPS [lower=better]", "#9467bd", best_lpips),
    ]
    for ax, (col, title, ylabel, color, best_val) in zip(axes, specs):
        ax.plot(epochs, df_val[col], marker="o", lw=1.9, color=color)
        ax.scatter([best_ep], [best_val], s=110, color="#d62728", zorder=5, label=f"Best ep {best_ep}: {best_val:.4f}")
        ax.axvline(10, color="gray", ls="--", lw=1, alpha=0.7, label="LR decay (ep 10)")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8)

    fig.suptitle("SRGAN x4 (Run 2) — Validation Curves & Model Selection (Epoch 18)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "fig2_validation_metrics_and_best_epoch.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_discriminator_dynamics(df: pd.DataFrame) -> Path:
    """Figure 3: Discriminator probabilities D(real) vs D(fake) and epoch runtime."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    epochs = df["epoch"]

    ax = axes[0]
    ax.plot(epochs, df["d_prob_real"], marker="o", lw=2, color="#1f77b4", label="Mean D(real)")
    ax.plot(epochs, df["d_prob_fake"], marker="o", lw=2, color="#ff7f0e", label="Mean D(fake)")
    ax.axhline(0.5, color="gray", ls="--", lw=1.2, label="Nash equilibrium (0.5)")
    ax.set_ylim(0.25, 0.80)
    ax.set_title("Discriminator Output Probabilities")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Sigmoid Probability")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.bar(epochs, df["epoch_time_seconds"], color="#4c72b0", alpha=0.85, label="Epoch duration (s)")
    mean_t = float(df["epoch_time_seconds"].mean())
    ax.axhline(mean_t, color="#d62728", ls="--", lw=1.5, label=f"Mean: {mean_t:.1f}s (~{mean_t/60:.2f} min)")
    ax.set_title("Training Time per Epoch (Tesla T4 GPU)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Seconds")
    ax.legend(fontsize=8)

    fig.suptitle("SRGAN x4 (Run 2) — Discriminator Stability & Compute Profile", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "fig3_discriminator_dynamics.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_run1_vs_run2() -> Path:
    """Figure 4: Honest Run 1 vs Run 2 configuration comparison & artifact availability."""
    run1_cfg = yaml.safe_load((CONFIGS_DIR / "params_repo_snapshot.yaml").read_text(encoding="utf-8"))
    run2_cfg = yaml.safe_load((CONFIGS_DIR / "srgan_config.yaml").read_text(encoding="utf-8"))

    rows = [
        ("Batch size", str(run1_cfg["srgan"]["batch_size"]), str(run2_cfg["srgan"]["batch_size"])),
        ("Epochs", str(run1_cfg["srgan"]["epochs"]), str(run2_cfg["srgan"]["epochs"])),
        ("Train repeat factor", str(run1_cfg["train"]["repeat"]), str(run2_cfg["train"]["repeat"])),
        ("Generator LR", str(run1_cfg["srgan"]["generator_lr"]), str(run2_cfg["srgan"]["generator_lr"])),
        ("Discriminator LR", str(run1_cfg["srgan"]["discriminator_lr"]), str(run2_cfg["srgan"]["discriminator_lr"])),
        (
            "Content loss weight (VGG)",
            str(run1_cfg["srgan"]["content_loss_weight"]),
            str(run2_cfg["srgan"]["content_loss_weight"]),
        ),
        (
            "Adversarial loss weight",
            str(run1_cfg["srgan"]["adversarial_loss_weight"]),
            str(run2_cfg["srgan"]["adversarial_loss_weight"]),
        ),
        (
            "Pixel L1 loss weight",
            "0.01 (code default; unset)",
            str(run2_cfg["srgan"]["pixel_loss_weight"]),
        ),
        (
            "StepLR (step_size / gamma)",
            f"{run1_cfg['srgan']['scheduler']['step_size']} / {run1_cfg['srgan']['scheduler']['gamma']}",
            f"{run2_cfg['srgan']['scheduler']['step_size']} / {run2_cfg['srgan']['scheduler']['gamma']}",
        ),
        ("Best epoch selection metric", "val_lpips (code default)", str(run2_cfg["srgan"]["select_metric"])),
        (
            "Workspace artifact status",
            "MISSING (sessions/srgan_x4_run1 empty)",
            "COMPLETE (20 epochs, ep18 best, test evaluated)",
        ),
        (
            "Verified test results",
            "Not exported (never fabricated)",
            "PSNR 22.9733 | SSIM 0.5396 | LPIPS 0.4332 | FID 194.17",
        ),
    ]

    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Parameter / Status", "Run 1 (params_repo_snapshot / v3 backup)", "Run 2 (srgan_config.yaml / v4_run2)"],
        cellLoc="left",
        loc="center",
        colWidths=[0.27, 0.365, 0.365],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.55)

    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#243b55")
            cell.set_text_props(color="white", fontweight="bold")
        elif r >= 11:
            cell.set_facecolor("#fff4e5" if c == 1 else "#e8f5e9")
        else:
            cell.set_facecolor("#f7f9fc" if r % 2 == 1 else "#ffffff")
        cell.set_edgecolor("#d0d7de")

    ax.set_title(
        "Run 1 vs Run 2 — Verified Configuration Differences & Experimental Artifact Status",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout()
    out = OUT_DIR / "fig4_run1_vs_run2_configuration_and_status.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_model_comparison(df_test: pd.DataFrame) -> Path:
    """Figure 5: Bicubic vs SRResNet vs SRGAN across PSNR, SSIM, LPIPS, and FID."""
    models = df_test["model"].tolist()
    colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6))
    specs = [
        ("psnr", "PSNR (dB) [higher=better]", "{:.2f}"),
        ("ssim", "SSIM [higher=better]", "{:.4f}"),
        ("lpips", "LPIPS (AlexNet) [lower=better]", "{:.4f}"),
        ("fid", "FID (Inception) [lower=better]", "{:.2f}"),
    ]

    for ax, (col, title, fmt) in zip(axes, specs):
        vals = df_test[col].astype(float).tolist()
        bars = ax.bar(models, vals, color=colors, width=0.58)
        ax.set_title(title)
        ymin = min(vals) * (0.90 if col != "psnr" else 0.94)
        ymax = max(vals) * 1.12
        ax.set_ylim(ymin, ymax)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (ymax - ymin) * 0.02,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    fig.suptitle(
        "DIV2K Test Set (400 patches, 4 crops/image): Distortion vs Perceptual Quality Trade-off",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = OUT_DIR / "fig5_srgan_vs_srresnet_vs_bicubic.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _annotate(img: Image.Image, label: str) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle([0, 0, out.width, 22], fill=(20, 20, 20))
    draw.text((6, 4), label, fill=(255, 255, 180))
    return out


def plot_qualitative_panel() -> Path:
    """Figure 6: Assemble existing test 4-way panels and saved validation LR/Bicubic/SRGAN/HR patches."""
    # Top part: existing 4-way test patches [Bicubique | SRResNet | SRGAN | HR]
    test_names = ["example_00.png", "example_01.png", "example_02.png", "example_04.png"]
    test_imgs = [Image.open(IMAGES_DIR / "test_examples" / n).convert("RGB") for n in test_names]

    # Bottom part: existing validation patches [LR (64x64) | Bicubic x4 | SRGAN | HR]
    val_ids = ["val_0801", "val_0860", "val_0900"]
    val_rows = []
    for vid in val_ids:
        lr = Image.open(IMAGES_DIR / "lr" / f"{vid}_lr.png").convert("RGB")
        bic = lr.resize((256, 256), Image.BICUBIC)
        lr_vis = lr.resize((256, 256), Image.NEAREST)
        srgan = Image.open(IMAGES_DIR / "srgan" / f"{vid}_srgan.png").convert("RGB")
        hr = Image.open(IMAGES_DIR / "hr" / f"{vid}_hr.png").convert("RGB")

        row_canvas = Image.new("RGB", (256 * 4, 256))
        row_canvas.paste(_annotate(lr_vis, f"{vid} LR 64x64 (nearest)"), (0, 0))
        row_canvas.paste(_annotate(bic, "Bicubic x4 (from LR)"), (256, 0))
        row_canvas.paste(_annotate(srgan, "SRGAN (Run 2)"), (512, 0))
        row_canvas.paste(_annotate(hr, "HR Ground Truth"), (768, 0))
        val_rows.append(row_canvas)

    fig, axes = plt.subplots(7, 1, figsize=(11, 19.5))
    for i, (ax, im, name) in enumerate(zip(axes[:4], test_imgs, test_names)):
        ax.imshow(np.asarray(im))
        ax.set_axis_off()
        if i == 0:
            ax.set_title(
                "Saved Test-Set Comparisons: Bicubic | SRResNet | SRGAN | HR Ground Truth (from evaluate_srgan.py)",
                fontsize=11,
                fontweight="bold",
                pad=6,
            )
        ax.text(4, 246, name, color="white", fontsize=8, bbox=dict(facecolor="black", alpha=0.6, pad=2))

    for i, (ax, im, vid) in enumerate(zip(axes[4:], val_rows, val_ids)):
        ax.imshow(np.asarray(im))
        ax.set_axis_off()
        if i == 0:
            ax.set_title(
                "Saved Validation Patches: LR (64x64) | Bicubic x4 | SRGAN | HR Ground Truth "
                "(SRResNet val patches not exported)",
                fontsize=11,
                fontweight="bold",
                pad=6,
            )

    fig.tight_layout(h_pad=0.6)
    out = OUT_DIR / "fig6_qualitative_comparison_panel.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    df_hist = pd.read_csv(METRICS_DIR / "training_history.csv")
    df_val = pd.read_csv(METRICS_DIR / "validation_metrics.csv")
    df_test = pd.read_csv(METRICS_DIR / "final_test_metrics.csv")

    outputs = [
        plot_training_losses_and_lr(df_hist),
        plot_validation_metrics(df_val),
        plot_discriminator_dynamics(df_hist),
        plot_run1_vs_run2(),
        plot_model_comparison(df_test),
        plot_qualitative_panel(),
    ]
    for p in outputs:
        print("Generated:", p.relative_to(PROJECT_ROOT).as_posix())


if __name__ == "__main__":
    main()
