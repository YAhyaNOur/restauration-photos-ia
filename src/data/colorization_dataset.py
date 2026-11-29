
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class ColorizationDataset(Dataset):
    """
    Dataset Pix2Pix pour la colorisation.

    Input  : image en niveaux de gris (1 canal)
    Target : image originale RGB (3 canaux)
    """

    def __init__(self, image_dir, split_file, image_size=256):
        self.image_dir = Path(image_dir)
        self.image_size = image_size

        split_path = Path(split_file)

        if not split_path.exists():
            raise FileNotFoundError(
                f"Fichier de split introuvable : {split_path}"
            )

        with open(split_path, "r", encoding="utf-8") as f:
            self.filenames = [
                line.strip()
                for line in f
                if line.strip()
            ]

        if not self.filenames:
            raise ValueError("Le fichier de split est vide.")

        missing_files = [
            name for name in self.filenames
            if not (self.image_dir / name).exists()
        ]

        if missing_files:
            raise FileNotFoundError(
                f"{len(missing_files)} images introuvables. "
                f"Exemple : {missing_files[:5]}"
            )

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        image_path = self.image_dir / self.filenames[index]

        image = Image.open(image_path).convert("RGB")

        # Redimensionnement carré en conservant les proportions,
        # puis recadrage au centre.
        image = ImageOps.fit(
            image,
            (self.image_size, self.image_size),
            method=Image.Resampling.BICUBIC
        )

        grayscale = image.convert("L")

        input_tensor = TF.to_tensor(grayscale)
        target_tensor = TF.to_tensor(image)

        # Normalisation dans [-1, 1]
        input_tensor = input_tensor * 2.0 - 1.0
        target_tensor = target_tensor * 2.0 - 1.0

        return input_tensor, target_tensor
