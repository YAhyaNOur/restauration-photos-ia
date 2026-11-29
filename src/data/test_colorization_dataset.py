
from torch.utils.data import DataLoader

from src.data.colorization_dataset import ColorizationDataset


# Configuration
IMAGE_SIZE = 256

# Création des trois datasets
train_dataset = ColorizationDataset(
    image_dir="data/raw/DIV2K_train_HR",
    split_file="splits/train.txt",
    image_size=IMAGE_SIZE
)

val_dataset = ColorizationDataset(
    image_dir="data/raw/DIV2K_valid_HR",
    split_file="splits/val.txt",
    image_size=IMAGE_SIZE
)

test_dataset = ColorizationDataset(
    image_dir="data/raw/DIV2K_train_HR",
    split_file="splits/test.txt",
    image_size=IMAGE_SIZE
)

# Affichage des tailles
print("Nombre d'images TRAIN :", len(train_dataset))
print("Nombre d'images VALIDATION :", len(val_dataset))
print("Nombre d'images TEST :", len(test_dataset))

# Vérification d'un batch
loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True
)

grayscale, rgb = next(iter(loader))

print("\n--- Vérification des tenseurs ---")
print("Input shape :", grayscale.shape)
print("Target shape :", rgb.shape)

print("Input min/max :",
      grayscale.min().item(),
      grayscale.max().item())

print("Target min/max :",
      rgb.min().item(),
      rgb.max().item())
