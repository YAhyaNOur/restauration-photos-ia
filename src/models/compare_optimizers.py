
import argparse
import random
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
import yaml

from torch.utils.data import ConcatDataset, DataLoader

from src.data.dataset import create_dataset_from_config
from src.models.srresnet import create_model_from_config
from src.utils.metrics import calculate_psnr, calculate_ssim


ROOT_DIR = Path(__file__).resolve().parents[2]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0

    for lr, hr in loader:
        lr = lr.to(device)
        hr = hr.to(device)

        optimizer.zero_grad()

        sr = model(lr)
        loss = criterion(sr, hr)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / max(1, len(loader))


def evaluate(model, loader, device):
    model.eval()

    total_psnr = 0.0
    total_ssim = 0.0
    total_images = 0

    with torch.inference_mode():
        for lr, hr in loader:
            lr = lr.to(device)
            hr = hr.to(device)

            sr = model(lr)

            batch_size = lr.size(0)

            total_psnr += calculate_psnr(sr, hr) * batch_size
            total_ssim += calculate_ssim(sr, hr) * batch_size

            total_images += batch_size

    if total_images == 0:
        return 0.0, 0.0

    return (
        total_psnr / total_images,
        total_ssim / total_images
    )


def create_optimizer(name, model):
    if name == "Adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=0.0001
        )

    if name == "SGD":
        return torch.optim.SGD(
            model.parameters(),
            lr=0.001,
            momentum=0.9
        )

    raise ValueError(f"Optimiseur inconnu : {name}")


def run_experiment(optimizer_name, config, epochs, device):

    seed = config["train"]["seed"]
    set_seed(seed)

    print("\n" + "=" * 55)
    print(f"ENTRAINEMENT AVEC {optimizer_name}")
    print("=" * 55)

    # Dataset
    train_dataset = create_dataset_from_config(
        "train", "params.yaml"
    )

    train_dataset = ConcatDataset(
        [train_dataset] * config["train"].get("repeat", 1)
    )

    val_dataset = create_dataset_from_config(
        "val", "params.yaml"
    )

    # Reproduire le même ordre de mélange pour chaque optimiseur
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["train"]["num_workers"],
        pin_memory=(device.type == "cuda"),
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=False,
        num_workers=config["train"]["num_workers"]
    )

    # Initialisation identique des poids grâce à la seed
    model = create_model_from_config("params.yaml").to(device)

    optimizer = create_optimizer(optimizer_name, model)
    criterion = nn.L1Loss()

    checkpoint_dir = (
        ROOT_DIR / "checkpoints" / "optimizer_comparison"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"{optimizer_name.lower()}_best.pt"

    best_psnr = float("-inf")

    learning_rate = (
        0.0001 if optimizer_name == "Adam" else 0.001
    )

    with mlflow.start_run(
        run_name=f"srresnet_{optimizer_name.lower()}_comparison"
    ):

        mlflow.log_params({
            "optimizer": optimizer_name,
            "learning_rate": learning_rate,
            "batch_size": config["train"]["batch_size"],
            "epochs": epochs,
            "num_blocks": config["model"]["num_blocks"],
            "num_features": config["model"]["num_features"],
            "scale": config["model"]["scale"],
            "loss_function": "L1Loss",
            "seed": seed,
            "device": str(device)
        })

        if optimizer_name == "SGD":
            mlflow.log_param("momentum", 0.9)

        for epoch in range(1, epochs + 1):

            train_loss = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device
            )

            val_psnr, val_ssim = evaluate(
                model,
                val_loader,
                device
            )

            mlflow.log_metrics({
                "train_loss_l1": train_loss,
                "val_psnr": val_psnr,
                "val_ssim": val_ssim
            }, step=epoch)

            print(
                f"[{optimizer_name}] "
                f"Epoch {epoch}/{epochs} | "
                f"Loss: {train_loss:.5f} | "
                f"PSNR: {val_psnr:.4f} | "
                f"SSIM: {val_ssim:.4f}"
            )

            if val_psnr > best_psnr:
                best_psnr = val_psnr

                torch.save({
                    "epoch": epoch,
                    "optimizer": optimizer_name,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_psnr": val_psnr,
                    "val_ssim": val_ssim,
                    "config": config
                }, checkpoint_path)

        mlflow.log_artifact(
            str(checkpoint_path),
            artifact_path="checkpoints"
        )

        mlflow.log_metric("best_val_psnr", best_psnr)

    print(f"\nMeilleur PSNR {optimizer_name}: {best_psnr:.4f}")
    print(f"Checkpoint : {checkpoint_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="params.yaml"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=5
    )

    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_registry_uri("sqlite:///mlflow.db")

    mlflow.set_experiment("SRResNet_Optimizer_Comparison")

    print("Device :", device)
    print("MLflow experiment : SRResNet_Optimizer_Comparison")
    print("Epochs :", args.epochs)

    for optimizer_name in ["Adam", "SGD"]:
        run_experiment(
            optimizer_name,
            config,
            args.epochs,
            device
        )

    print("\nComparaison terminée !")


if __name__ == "__main__":
    main()
