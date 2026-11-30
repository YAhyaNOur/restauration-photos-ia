from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
import yaml

from src.models.srresnet import create_model_from_config

ROOT_DIR = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = ROOT_DIR / "checkpoints" / "srresnet_best.pt"
CONFIG_PATH = ROOT_DIR / "params.yaml"

MODEL_NAME = "SRResNet_X4"


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint introuvable : {CHECKPOINT_PATH}")

    # Charger la configuration
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Reconstruire l'architecture
    model = create_model_from_config(str(CONFIG_PATH))

    # Charger le meilleur checkpoint
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Vérifier le fonctionnement du modèle
    input_example = torch.randn(1, 3, 64, 64)

    with torch.no_grad():
        output = model(input_example)

    assert output.shape == (1, 3, 256, 256), (
        f"Sortie inattendue : {output.shape}"
    )

    # Utiliser le même backend MLflow que le projet
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_registry_uri("sqlite:///mlflow.db")

    mlflow.set_experiment("SRResNet_Baseline")

    with mlflow.start_run(run_name="register_srresnet_x4"):
        mlflow.log_params({
            "scale": cfg["model"]["scale"],
            "num_features": cfg["model"]["num_features"],
            "num_blocks": cfg["model"]["num_blocks"],
            "source_checkpoint": "checkpoints/srresnet_best.pt",
            "source_epoch": checkpoint["epoch"],
        })

        mlflow.log_metrics({
            "val_psnr": checkpoint["val_psnr"],
            "val_ssim": checkpoint["val_ssim"],
        })

        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="registered_model",
            registered_model_name=MODEL_NAME,
            input_example=input_example.numpy(),
            await_registration_for=300,
        )

    print("\nEnregistrement terminé !")
    print("Modèle :", MODEL_NAME)
    print("Epoch :", checkpoint["epoch"])
    print("PSNR :", checkpoint["val_psnr"])
    print("SSIM :", checkpoint["val_ssim"])
    print("Input :", tuple(input_example.shape))
    print("Output :", tuple(output.shape))


if __name__ == "__main__":
    main()
