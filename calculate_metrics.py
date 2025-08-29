from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.io import imread
from sewar.full_ref import mse, uqi
import pyiqa
import torch
import torchvision.transforms as T
from PIL import Image
import sys
import os

# Usage: python calculate_metrics.py path_to_restored path_to_gt_or_noisy

restored_path = sys.argv[1]
reference_path = sys.argv[2]

# Load images
restored = imread(restored_path)
reference = imread(reference_path)

# Ensure the shapes match
if restored.shape != reference.shape:
    raise ValueError(f"Image shapes do not match: {restored.shape} vs {reference.shape}")

# Convert to [0, 1] if needed
if restored.max() > 1:
    restored = restored / 255.0
    reference = reference / 255.0

# Calculate metrics
psnr_val = psnr(reference, restored, data_range=1.0)
ssim_val = ssim(reference, restored, data_range=1.0, channel_axis=-1)

mse_val = mse(reference, restored)
uqi_val = uqi(reference, restored)

# Calculate FSIM using pyiqa
fsim_metric = pyiqa.create_metric('fsim')

# Convert NumPy arrays to PIL Images, then to tensors
restored_img = Image.fromarray((restored * 255).astype('uint8'))
reference_img = Image.fromarray((reference * 255).astype('uint8'))

transform = T.ToTensor()
restored_tensor = transform(restored_img).unsqueeze(0)
reference_tensor = transform(reference_img).unsqueeze(0)

fsim_val = fsim_metric(restored_tensor, reference_tensor).item()

print(f"PSNR: {psnr_val:.4f} dB")
print(f"SSIM: {ssim_val:.4f}")
print(f"MSE: {mse_val:.4f}")
print(f"UQI: {uqi_val:.4f}")
print(f"FSIM: {fsim_val:.4f}")
