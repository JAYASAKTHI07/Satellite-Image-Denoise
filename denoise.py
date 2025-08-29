import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load image
image = cv2.imread('desert(1).jpg')  # Replace with your image path
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = image.astype(np.float32) / 255.0  # Normalize to [0,1]

# Noise parameters
mean = 0
stddev = 0.05  # Standard deviation (adjust this to control noise level)

# Generate Gaussian noise
gaussian_noise = np.random.normal(mean, stddev, image.shape)

# Add noise and clip values to [0, 1]
noisy_image = image + gaussian_noise
noisy_image = np.clip(noisy_image, 0, 1)

# Convert to 8-bit image for viewing
noisy_image_uint8 = (noisy_image * 255).astype(np.uint8)

# Show original vs noisy
plt.figure(figsize=(10,5))
plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(image)
plt.axis('off')

plt.subplot(1, 2, 2)
plt.title("Image with Gaussian Noise")
plt.imshow(noisy_image)
plt.axis('off')

plt.tight_layout()
plt.show()

# Optionally save the image
cv2.imwrite('noisy_image.jpg', cv2.cvtColor(noisy_image_uint8, cv2.COLOR_RGB2BGR))