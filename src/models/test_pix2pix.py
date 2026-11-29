
import torch

from src.models.pix2pix import (
    UNetGenerator,
    PatchGANDiscriminator
)

device = torch.device("cpu")

generator = UNetGenerator().to(device)
discriminator = PatchGANDiscriminator().to(device)

# Batch de deux images grayscale 256x256
x = torch.randn(2, 1, 256, 256)

# Génération RGB
generated = generator(x)

# Évaluation par le discriminateur
prediction = discriminator(x, generated)

print("Input :", x.shape)
print("Generator output :", generated.shape)
print("Discriminator output :", prediction.shape)

print("Generator parameters:",
      sum(p.numel() for p in generator.parameters()))

print("Discriminator parameters:",
      sum(p.numel() for p in discriminator.parameters()))
