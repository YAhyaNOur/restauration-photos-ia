
import sys
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch
import yaml
from PIL import Image
import torchvision.transforms.functional as TF

# Racine du projet
ROOT_DIR = Path(__file__).resolve().parents[3]

# Permet d'importer src.models depuis le backend
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.srresnet import create_model_from_config

CHECKPOINT_PATH = ROOT_DIR / "checkpoints" / "srresnet_best.pt"
CONFIG_PATH = ROOT_DIR / "params.yaml"

MODEL_URI = "models:/SRResNet_X4/1"
TRACKING_URI = f"sqlite:///{ROOT_DIR / 'mlflow.db'}"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_checkpoint_model = None
_registry_model = None


def load_checkpoint_model():
    """Charge l'architecture originale et ses poids PyTorch."""

    global _checkpoint_model

    if _checkpoint_model is None:
        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"Checkpoint introuvable : {CHECKPOINT_PATH}"
            )

        model = create_model_from_config(str(CONFIG_PATH))

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        model.eval()

        _checkpoint_model = model

        print("Checkpoint SRResNet chargé.")
        print("Epoch :", checkpoint["epoch"])
        print("PSNR :", checkpoint["val_psnr"])
        print("SSIM :", checkpoint["val_ssim"])
        print("Device :", DEVICE)

    return _checkpoint_model


def load_registry_model():
    """Récupère le modèle versionné depuis MLflow."""

    global _registry_model

    if _registry_model is None:
        mlflow.set_tracking_uri(TRACKING_URI)
        mlflow.set_registry_uri(TRACKING_URI)

        _registry_model = mlflow.pytorch.load_model(
            MODEL_URI,
            map_location="cpu"
        )

        print("Modèle MLflow chargé :", MODEL_URI)
        print("Type :", type(_registry_model).__name__)

    return _registry_model


def super_resolve(image: Image.Image) -> Image.Image:
    """Effectue la super-résolution x4 avec le checkpoint original."""

    model = load_checkpoint_model()

    image = image.convert("RGB")
    tensor = TF.to_tensor(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        output = model(tensor)
        output = torch.clamp(output, 0.0, 1.0)

    return TF.to_pil_image(output.squeeze(0).cpu())


def get_model_status():
    """Expose l'état des deux sources de modèles."""

    return {
        "checkpoint": CHECKPOINT_PATH.exists(),
        "mlflow_registry": _registry_model is not None,
        "model_name": "SRResNet_X4",
        "version": "1",
        "device": str(DEVICE)
    }
