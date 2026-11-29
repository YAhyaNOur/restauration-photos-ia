
import random
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
import yaml

from torch.optim import Adam
from torch.utils.data import DataLoader

from src.data.colorization_dataset import ColorizationDataset
from src.models.pix2pix import UNetGenerator, PatchGANDiscriminator


# ============================================================
# 1. CONFIGURATION
# ============================================================

CONFIG_PATH = Path("params_pix2pix.yaml")

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

data_config = config["data"]
train_config = config["train"]
mlflow_config = config["mlflow"]

SEED = train_config["seed"]
BATCH_SIZE = train_config["batch_size"]
EPOCHS = train_config["epochs"]
IMAGE_SIZE = data_config["image_size"]

LR_G = train_config["lr_generator"]
LR_D = train_config["lr_discriminator"]

BETA1 = train_config["beta1"]
BETA2 = train_config["beta2"]
LAMBDA_L1 = train_config["lambda_l1"]

NUM_WORKERS = train_config["num_workers"]


# ============================================================
# 2. REPRODUCTIBILITE
# ============================================================

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("PIX2PIX - IMAGE COLORIZATION")
print("=" * 60)
print("Device :", device)

if device.type == "cuda":
    print("GPU :", torch.cuda.get_device_name(0))


# ============================================================
# 3. CREATION DES DOSSIERS
# ============================================================

CHECKPOINT_DIR = Path("checkpoints/pix2pix")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_DIR = Path("results/pix2pix")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BEST_GENERATOR_PATH = CHECKPOINT_DIR / "best_generator.pt"
LAST_CHECKPOINT_PATH = CHECKPOINT_DIR / "last_checkpoint.pt"


# ============================================================
# 4. CHARGEMENT DES DATASETS
# ============================================================

splits_dir = Path(data_config["splits_dir"])

train_dataset = ColorizationDataset(
    image_dir=data_config["train_dir"],
    split_file=splits_dir / "train.txt",
    image_size=IMAGE_SIZE
)

val_dataset = ColorizationDataset(
    image_dir=data_config["valid_dir"],
    split_file=splits_dir / "val.txt",
    image_size=IMAGE_SIZE
)

test_dataset = ColorizationDataset(
    image_dir=data_config["train_dir"],
    split_file=splits_dir / "test.txt",
    image_size=IMAGE_SIZE
)

print("\n--- DATASETS ---")
print("Train :", len(train_dataset))
print("Validation :", len(val_dataset))
print("Test :", len(test_dataset))


# ============================================================
# 5. DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda"),
    drop_last=False
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(device.type == "cuda")
)


# ============================================================
# 6. INITIALISATION DES MODELES
# ============================================================

generator = UNetGenerator(
    in_channels=data_config["input_channels"],
    out_channels=data_config["output_channels"]
).to(device)

discriminator = PatchGANDiscriminator(
    in_channels=(
        data_config["input_channels"]
        + data_config["output_channels"]
    )
).to(device)

print("\n--- MODELS ---")
print("Generator : U-Net")
print("Discriminator : PatchGAN")

total_g = sum(p.numel() for p in generator.parameters())
total_d = sum(p.numel() for p in discriminator.parameters())

print("Generator parameters :", f"{total_g:,}")
print("Discriminator parameters :", f"{total_d:,}")


# ============================================================
# 7. LOSSES ET OPTIMISEURS
# ============================================================

adversarial_loss = nn.BCEWithLogitsLoss()
l1_loss = nn.L1Loss()

optimizer_g = Adam(
    generator.parameters(),
    lr=LR_G,
    betas=(BETA1, BETA2)
)

optimizer_d = Adam(
    discriminator.parameters(),
    lr=LR_D,
    betas=(BETA1, BETA2)
)


# ============================================================
# 8. FONCTION D'EVALUATION
# ============================================================

def evaluate(model, loader):
    model.eval()

    total_l1 = 0.0
    total_psnr = 0.0
    total_images = 0

    with torch.inference_mode():
        for grayscale, real_rgb in loader:

            grayscale = grayscale.to(device)
            real_rgb = real_rgb.to(device)

            fake_rgb = model(grayscale)

            batch_size = grayscale.size(0)

            # L1 Loss
            loss = l1_loss(fake_rgb, real_rgb)
            total_l1 += loss.item() * batch_size

            # Conversion [-1, 1] vers [0, 1]
            fake_01 = (fake_rgb + 1.0) / 2.0
            real_01 = (real_rgb + 1.0) / 2.0

            # PSNR
            mse = torch.mean(
                (fake_01 - real_01) ** 2,
                dim=(1, 2, 3)
            )

            psnr = 10.0 * torch.log10(
                1.0 / torch.clamp(mse, min=1e-10)
            )

            total_psnr += psnr.sum().item()
            total_images += batch_size

    return {
        "l1": total_l1 / total_images,
        "psnr": total_psnr / total_images
    }


# ============================================================
# 9. INITIALISATION MLFLOW
# ============================================================

mlflow.set_experiment(
    mlflow_config["experiment_name"]
)

history = []
best_val_l1 = float("inf")


# ============================================================
# 10. ENTRAINEMENT PIX2PIX
# ============================================================

with mlflow.start_run(run_name=mlflow_config["run_name"]):

    # Enregistrement des hyperparametres
    mlflow.log_params({
        "architecture": "Pix2Pix",
        "generator": "UNet",
        "discriminator": "PatchGAN",
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "learning_rate_generator": LR_G,
        "learning_rate_discriminator": LR_D,
        "beta1": BETA1,
        "beta2": BETA2,
        "lambda_l1": LAMBDA_L1,
        "train_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "test_images": len(test_dataset),
        "seed": SEED
    })

    for epoch in range(EPOCHS):

        generator.train()
        discriminator.train()

        total_g_loss = 0.0
        total_d_loss = 0.0
        total_gan_loss = 0.0
        total_l1_loss = 0.0

        for grayscale, real_rgb in train_loader:

            grayscale = grayscale.to(device)
            real_rgb = real_rgb.to(device)

            # ------------------------------------------------
            # A. ENTRAINEMENT DU DISCRIMINATEUR
            # ------------------------------------------------

            optimizer_d.zero_grad(set_to_none=True)

            with torch.no_grad():
                fake_rgb = generator(grayscale)

            # Prediction sur les vraies images
            real_prediction = discriminator(
                grayscale,
                real_rgb
            )

            # Prediction sur les images generees
            fake_prediction = discriminator(
                grayscale,
                fake_rgb.detach()
            )

            real_labels = torch.ones_like(real_prediction)
            fake_labels = torch.zeros_like(fake_prediction)

            loss_real = adversarial_loss(
                real_prediction,
                real_labels
            )

            loss_fake = adversarial_loss(
                fake_prediction,
                fake_labels
            )

            loss_d = (loss_real + loss_fake) / 2.0

            loss_d.backward()
            optimizer_d.step()

            # ------------------------------------------------
            # B. ENTRAINEMENT DU GENERATEUR
            # ------------------------------------------------

            optimizer_g.zero_grad(set_to_none=True)

            # Gel des parametres du discriminateur
            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)

            fake_rgb = generator(grayscale)

            fake_prediction = discriminator(
                grayscale,
                fake_rgb
            )

            # Le generateur veut tromper le discriminateur
            valid_labels = torch.ones_like(fake_prediction)

            loss_gan = adversarial_loss(
                fake_prediction,
                valid_labels
            )

            # Reconstruction de l'image RGB
            loss_l1 = l1_loss(
                fake_rgb,
                real_rgb
            )

            # Loss totale du generateur
            loss_g = loss_gan + LAMBDA_L1 * loss_l1

            loss_g.backward()
            optimizer_g.step()

            # Reactivation des parametres du discriminateur
            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)

            # Accumulation des losses
            batch_size = grayscale.size(0)

            total_g_loss += loss_g.item() * batch_size
            total_d_loss += loss_d.item() * batch_size
            total_gan_loss += loss_gan.item() * batch_size
            total_l1_loss += loss_l1.item() * batch_size

        # ----------------------------------------------------
        # C. MOYENNES DES LOSSES TRAIN
        # ----------------------------------------------------

        n_train = len(train_dataset)

        avg_g_loss = total_g_loss / n_train
        avg_d_loss = total_d_loss / n_train
        avg_gan_loss = total_gan_loss / n_train
        avg_l1_loss = total_l1_loss / n_train

        # ----------------------------------------------------
        # D. VALIDATION
        # ----------------------------------------------------

        val_metrics = evaluate(generator, val_loader)

        val_l1 = val_metrics["l1"]
        val_psnr = val_metrics["psnr"]

        print(
            f"\nEpoch [{epoch + 1}/{EPOCHS}] "
            f"| G Loss: {avg_g_loss:.4f} "
            f"| D Loss: {avg_d_loss:.4f} "
            f"| GAN Loss: {avg_gan_loss:.4f} "
            f"| L1 Loss: {avg_l1_loss:.4f} "
            f"| Val L1: {val_l1:.4f} "
            f"| Val PSNR: {val_psnr:.2f} dB"
        )

        # ----------------------------------------------------
        # E. LOGGING MLFLOW
        # ----------------------------------------------------

        mlflow.log_metrics({
            "train_generator_loss": avg_g_loss,
            "train_discriminator_loss": avg_d_loss,
            "train_gan_loss": avg_gan_loss,
            "train_l1_loss": avg_l1_loss,
            "validation_l1": val_l1,
            "validation_psnr": val_psnr
        }, step=epoch + 1)

        history.append({
            "epoch": epoch + 1,
            "train_generator_loss": avg_g_loss,
            "train_discriminator_loss": avg_d_loss,
            "train_gan_loss": avg_gan_loss,
            "train_l1_loss": avg_l1_loss,
            "validation_l1": val_l1,
            "validation_psnr": val_psnr
        })

        # ----------------------------------------------------
        # F. SAUVEGARDE DU MEILLEUR GENERATEUR
        # ----------------------------------------------------

        if val_l1 < best_val_l1:

            best_val_l1 = val_l1

            torch.save(
                generator.state_dict(),
                BEST_GENERATOR_PATH
            )

            print(
                "Meilleur generateur sauvegarde ! "
                f"(Val L1 = {best_val_l1:.4f})"
            )

        # ----------------------------------------------------
        # G. SAUVEGARDE DU CHECKPOINT COMPLET
        # ----------------------------------------------------

        torch.save({
            "epoch": epoch + 1,
            "generator_state_dict": generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_g_state_dict": optimizer_g.state_dict(),
            "optimizer_d_state_dict": optimizer_d.state_dict(),
            "best_val_l1": best_val_l1,
            "config": config
        }, LAST_CHECKPOINT_PATH)

    # ========================================================
    # 11. EVALUATION FINALE SUR LE TEST SET
    # ========================================================

    print("\n" + "=" * 60)
    print("EVALUATION FINALE SUR TEST")
    print("=" * 60)

    if not BEST_GENERATOR_PATH.exists():
        raise FileNotFoundError(
            "Aucun meilleur generateur n'a ete sauvegarde."
        )

    generator.load_state_dict(
        torch.load(BEST_GENERATOR_PATH, map_location=device)
    )

    test_metrics = evaluate(generator, test_loader)

    print("Test L1 :", round(test_metrics["l1"], 4))
    print("Test PSNR :", round(test_metrics["psnr"], 2), "dB")

    mlflow.log_metrics({
        "test_l1": test_metrics["l1"],
        "test_psnr": test_metrics["psnr"]
    })

    # Sauvegarde des metriques dans un CSV
    import csv

    history_path = RESULTS_DIR / "training_history.csv"

    with open(history_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)

    mlflow.log_artifact(str(history_path))
    mlflow.log_artifact(str(BEST_GENERATOR_PATH))
    mlflow.log_artifact(str(LAST_CHECKPOINT_PATH))

    print("\nEntrainement termine.")
    print("Meilleur generateur :", BEST_GENERATOR_PATH)
    print("Checkpoint final :", LAST_CHECKPOINT_PATH)
    print("Historique :", history_path)
