import streamlit as st
import torch
import cv2
import numpy as np
import albumentations as A
from segmentation_models_pytorch import Unet
import matplotlib.pyplot as plt
from torch import nn
from segmentation_models_pytorch.losses import DiceLoss

# Constants (matched from your notebook)
IMG_SIZE = 512
ENCODER = 'timm-efficientnet-b0'
WEIGHTS = 'imagenet'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_PATH = 'saved_model/best-model.pt'  # Adjust if needed

# Define the model class (same as in your notebook)
class SegmentationModel(nn.Module):
    def __init__(self):
        super(SegmentationModel, self).__init__()
        self.backbone = Unet(
            encoder_name=ENCODER,
            encoder_weights=WEIGHTS,
            in_channels=3,
            classes=1,
            activation=None
        )

    def forward(self, images, masks=None):
        logits = self.backbone(images)
        if masks is not None:
            return logits, DiceLoss(mode='binary')(logits, masks) + nn.BCEWithLogitsLoss()(logits, masks)
        return logits

# Load the model
@st.cache_resource
def load_model():
    model = SegmentationModel()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

# Augmentations for validation/inference
def get_valid_augs():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE)
    ])

# Preprocess function
def preprocess_image(uploaded_file):
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Apply augmentations (resize)
    augs = get_valid_augs()
    augmented = augs(image=image)
    image = augmented['image']
    
    # Transpose and convert to tensor
    image = np.transpose(image, (2, 0, 1)).astype(np.float32)
    image = torch.Tensor(image) / 255.0
    return image

# Inference function
def predict(image_tensor):
    with torch.no_grad():
        logits_mask = model(image_tensor.to(DEVICE).unsqueeze(0))  # (C, H, W) -> (1, C, H, W)
        pred_mask = torch.sigmoid(logits_mask)
        pred_mask = (pred_mask > 0.5) * 1.0
    return pred_mask.squeeze().cpu().numpy()  # (H, W)

# Display function (similar to helper.show_image, but for original and pred only)
def show_images(original, pred_mask):
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    
    # Original image: Permute from (C, H, W) to (H, W, C)
    original_np = original.permute(1, 2, 0).cpu().numpy()
    
    axs[0].imshow(original_np)
    axs[0].set_title('Original Image')
    axs[0].axis('off')
    
    # Predicted mask (grayscale)
    axs[1].imshow(pred_mask, cmap='gray')
    axs[1].set_title('Predicted Mask')
    axs[1].axis('off')
    
    st.pyplot(fig)

# Streamlit App
st.title("Aerial Image Segmentation App")

# Sidebar with hideable expander for model details
with st.sidebar.expander("Model Details", expanded=True):
    st.markdown("""
    **Model Architecture:** U-Net with timm-efficientnet-b0 backbone  
    **Pretrained Weights:** ImageNet  
    **Input Channels:** 3 (RGB)  
    **Output Classes:** 1 (Binary segmentation for roads)  
    **Training Loss:** Dice Loss + BCEWithLogitsLoss  
    **Optimizer:** Adam (LR=0.003)  
    **Batch Size:** 8  
    **Epochs Trained:** 25  
    **Dataset:** Road Segmentation Dataset  
    **Image Size:** 512x512  
    **Device:** GPU (if available)  
    """)

# File uploader
uploaded_file = st.file_uploader("Upload an aerial image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Preprocess
    image_tensor = preprocess_image(uploaded_file)
    
    # Predict
    pred_mask = predict(image_tensor)
    
    # Display
    show_images(image_tensor, pred_mask)
