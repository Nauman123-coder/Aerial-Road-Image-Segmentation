# Aerial Road Image Segmentation

![Model Output Demo](model_output.png)
* Original aerial image (left), Ground truth mask (middle), Model prediction (right)*


## Project Overview

This is a Streamlit web application for semantic segmentation of roads (and buildings) in aerial/drone images using a deep learning model.

Users can upload any aerial image (JPG/PNG), and the app instantly resizes it to 512x512, runs inference with a pre-trained U-Net model, and displays the predicted binary mask highlighting roads/buildings.

## Why This Project Matters

Aerial image segmentation is essential for:

- Urban planning and infrastructure mapping
- Autonomous driving and navigation systems
- Disaster response (e.g., identifying accessible roads)
- Environmental monitoring and land-use analysis

Automated segmentation saves hours of manual annotation and enables large-scale analysis of satellite/drone imagery.

## Model Details

- **Architecture**: U-Net with a timm-efficientnet-b0 encoder backbone (from segmentation-models-pytorch)
- **Input**: RGB images resized to 512×512
- **Output**: Binary mask (1 class: road/building pixels)
- **Loss Function**: Combined Dice Loss + BCEWithLogitsLoss
- **Training**: Adam optimizer on a custom aerial road dataset (train: 159 images, valid: 40 images)
- **Framework**: PyTorch

The model was trained for multiple epochs, with the best checkpoint (lowest validation loss) saved and used for inference.

## Dataset

The model was trained on an aerial image segmentation dataset containing high-resolution drone/satellite images with corresponding binary masks for roads and buildings.

## How to Run Locally

1. **Clone the repo:**
```bash
git clone https://github.com/Nauman123-coder/Aerial-Road-Image-Segmentation.git
cd Aerial-Road-Image-Segmentation
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the app:**
```bash
streamlit run app.py
```


---

Feel free to star ⭐ the repo if you find it useful! Contributions and feedback are welcome.
