import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import os
from runpy import run_path
from skimage import img_as_ubyte
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim
from sewar.full_ref import mse, uqi
import pyiqa
import cv2
import numpy as np
import streamlit as st
from PIL import Image
import io
import pandas as pd
import matplotlib.pyplot as plt

# Default input image path for demo
default_input_path = "desert(1).jpg"

st.set_page_config(page_title="Restormer Image Denoising Dashboard", layout="wide")
st.markdown("""
    <style>
    html, body, [class*="css"] {
        font-family: 'Segoe UI', sans-serif;
        background-color: #111827;
        color: #f9fafb;
    }
    h1, h2, h3 {
        color: #60a5fa;
    }
    .stButton>button {
        background-color: #10b981;
        color: white;
        border-radius: 8px;
        padding: 8px 20px;
        border: none;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        background-color: #059669;
        transform: scale(1.05);
    }
    .stDownloadButton>button {
        background-color: #3b82f6;
        color: white;
        border-radius: 8px;
        padding: 8px 20px;
        border: none;
        transition: all 0.2s ease;
    }
    .stDownloadButton>button:hover {
        background-color: #2563eb;
        transform: scale(1.05);
    }
    .metric-container {
        background-color: #1f2937;
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    img {
        border-radius: 10px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.5);
    }
    </style>
""", unsafe_allow_html=True)

st.title("🛰️ Restormer Satellite Image Denoising Dashboard")

col1, col2 = st.columns([1, 2], gap="large")

with col1:
    task = st.selectbox("Select Restoration Task", [
        'Motion_Deblurring',
        'Single_Image_Defocus_Deblurring',
        'Deraining',
        'Real_Denoising',
        'Gaussian_Gray_Denoising',
        'Gaussian_Color_Denoising'
    ])
    flora_boost = st.checkbox("🌿 Apply Artificial Flora Boost")
    uploaded_file = st.file_uploader("📤 Upload Satellite Image", type=["png", "jpg", "jpeg"])

with col2:
    st.markdown("### 📘 Description")
    st.markdown("This app enhances satellite images by removing noise using the Restormer model. You can choose the task type, optionally apply flora enhancement, and compare image quality using PSNR, SSIM, FSIM, MSE, and UQI.")

if uploaded_file:
    image = Image.open(uploaded_file).convert('RGB')
else:
    image = Image.open(default_input_path).convert('RGB')
    st.info("Using default noisy image (desert(1).jpg) for restoration.")
st.image(image, caption="🖼️ Noisy Input Image", width=380)
img_np = np.array(image)

def get_weights_and_parameters(task, parameters):
    if task == 'Motion_Deblurring':
        weights = os.path.join('Motion_Deblurring', 'pretrained_models', 'motion_deblurring.pth')
    elif task == 'Single_Image_Defocus_Deblurring':
        weights = os.path.join('Defocus_Deblurring', 'pretrained_models', 'single_image_defocus_deblurring.pth')
    elif task == 'Deraining':
        weights = os.path.join('Deraining', 'pretrained_models', 'deraining.pth')
    elif task == 'Real_Denoising':
        weights = os.path.join('Denoising', 'pretrained_models', 'real_denoising.pth')
        parameters['LayerNorm_type'] = 'BiasFree'
    elif task == 'Gaussian_Color_Denoising':
        weights = os.path.join('Denoising', 'pretrained_models', 'gaussian_color_denoising_sigma50.pth')
        parameters['LayerNorm_type'] = 'BiasFree'
    elif task == 'Gaussian_Gray_Denoising':
        weights = os.path.join('Denoising', 'pretrained_models', 'gaussian_gray_denoising_blind.pth')
        parameters['inp_channels'] = 1
        parameters['out_channels'] = 1
        parameters['LayerNorm_type'] = 'BiasFree'
    return weights, parameters

parameters = {'inp_channels':3, 'out_channels':3, 'dim':48, 'num_blocks':[4,6,6,8], 'num_refinement_blocks':4, 'heads':[1,2,4,8], 'ffn_expansion_factor':2.66, 'bias':False, 'LayerNorm_type':'WithBias', 'dual_pixel_task':False}
weights, parameters = get_weights_and_parameters(task, parameters)

load_arch = run_path(os.path.join('basicsr', 'models', 'archs', 'restormer_arch.py'))
model = load_arch['Restormer'](**parameters)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
checkpoint = torch.load(weights)
model.load_state_dict(checkpoint['params'])
model.eval()

img_multiple_of = 8
if torch.cuda.is_available():
    torch.cuda.empty_cache()

if task == 'Gaussian_Gray_Denoising':
    img_np = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    img_np = np.expand_dims(img_np, axis=2)

input_ = torch.from_numpy(img_np).float().div(255.).permute(2,0,1).unsqueeze(0).to(device)
height, width = input_.shape[2], input_.shape[3]
H = ((height + img_multiple_of) // img_multiple_of) * img_multiple_of
W = ((width + img_multiple_of) // img_multiple_of) * img_multiple_of
padh = H - height if height % img_multiple_of != 0 else 0
padw = W - width if width % img_multiple_of != 0 else 0
input_ = F.pad(input_, (0, padw, 0, padh), 'reflect')

with st.spinner("🔄 Running Restormer model. Please wait..."):
    with torch.no_grad():
            restored = model(input_)
    restored = torch.clamp(restored, 0, 1)
    restored = restored[:, :, :height, :width].permute(0, 2, 3, 1).cpu().detach().numpy()
    restored_img = img_as_ubyte(restored[0])

restored_pil = Image.fromarray(restored_img)

# Apply image sharpening for additional clarity
kernel_sharpening = np.array([[0, -1, 0],
                              [-1, 5,-1],
                              [0, -1, 0]])
sharpened_img = cv2.filter2D(restored_img, -1, kernel_sharpening)
restored_img = sharpened_img
restored_pil = Image.fromarray(restored_img)

# Apply CLAHE to enhance contrast for better visual clarity
img_yuv = cv2.cvtColor(restored_img, cv2.COLOR_RGB2YUV)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
img_yuv[:, :, 0] = clahe.apply(img_yuv[:, :, 0])
restored_img = cv2.cvtColor(img_yuv, cv2.COLOR_YUV2RGB)
restored_pil = Image.fromarray(restored_img)

original_float = img_np.astype(np.float32) / 255.0
restored_float = restored_img.astype(np.float32) / 255.0

if restored_float.shape != original_float.shape:
    restored_float = cv2.resize(restored_float, (original_float.shape[1], original_float.shape[0]))

psnr_value = compare_psnr(original_float, restored_float, data_range=1.0)
mse_value = mse(img_np.astype(np.float32), restored_img.astype(np.float32))
ssim_value = compare_ssim(cv2.cvtColor((original_float*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)/255., cv2.cvtColor((restored_float*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)/255., data_range=1.0)
uqi_value = uqi(cv2.cvtColor((original_float*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)/255., cv2.cvtColor((restored_float*255).astype(np.uint8), cv2.COLOR_RGB2GRAY)/255.)
fsim_metric = pyiqa.create_metric('fsim')
fsim_value = fsim_metric(restored_pil, image).item()

st.subheader("📊 Quality Metrics Dashboard")
with st.container():
    metric1, metric2, metric3 = st.columns(3)
    metric1.markdown(f"<div class='metric-container'><h4>PSNR (dB)</h4><p style='font-size: 24px;'>{psnr_value:.2f}</p></div>", unsafe_allow_html=True)
    metric2.markdown(f"<div class='metric-container'><h4>MSE</h4><p style='font-size: 24px;'>{mse_value:.4f}</p></div>", unsafe_allow_html=True)
    metric3.markdown(f"<div class='metric-container'><h4>UQI</h4><p style='font-size: 24px;'>{uqi_value:.4f}</p></div>", unsafe_allow_html=True)

    metric4, metric5 = st.columns(2)
    metric4.markdown(f"<div class='metric-container'><h4>SSIM</h4><p style='font-size: 24px;'>{ssim_value:.4f}</p></div>", unsafe_allow_html=True)
    metric5.markdown(f"<div class='metric-container'><h4>FSIM</h4><p style='font-size: 24px;'>{fsim_value:.4f}</p></div>", unsafe_allow_html=True)

metrics_data = {
    'Metric': ['PSNR (dB)', 'MSE', 'UQI', 'SSIM', 'FSIM'],
    'Value': [psnr_value, mse_value, uqi_value, ssim_value, fsim_value]
}
metrics_df = pd.DataFrame(metrics_data)
st.bar_chart(metrics_df.set_index('Metric'))

st.subheader("🖼️ Restored vs Original Image")
col_img1, col_img2 = st.columns(2)
col_img1.image(image, caption="Original Image", width=350)
col_img2.image(restored_pil, caption="Restored Image", width=350)

if flora_boost:
    st.subheader("🌿 Flora-Enhanced Output")
    hsv = cv2.cvtColor(restored_img, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    mask = (h > 35) & (h < 85) & (s > 60)
    enhancement = cv2.detailEnhance(restored_img, sigma_s=10, sigma_r=0.15)
    restored_img[mask] = enhancement[mask]
    restored_pil = Image.fromarray(restored_img)
    st.image(restored_pil, caption="Flora Enhanced Output", width=700)

buf = io.BytesIO()
restored_pil.save(buf, format="PNG")
byte_im = buf.getvalue()

st.download_button(
    label="📥 Download Restored Image",
    data=byte_im,
    file_name="restored_image.png",
    mime="image/png"
)