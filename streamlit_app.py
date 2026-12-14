import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import io
import os
import datetime
import uuid
from fpdf import FPDF

st.set_page_config(
    page_title="SafeBite Food Safety Inspector",
    page_icon="🛡️",
    layout="wide"
)

st.set_option("client.toolbarMode", "minimal")

st.markdown("""
<style>
:root { --sb-green:#16834A; --sb-dark:#123B2A; --sb-pale:#EAF7EF; }
#MainMenu, footer, header { display:none !important; }
[data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], .stDeployButton { display:none !important; }
.stApp { background:linear-gradient(180deg,#F3FAF5 0%,#FFFFFF 48%); color:#183329; }
.block-container { max-width:1180px; padding-top:1.5rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#F0F8F2; border-right:1px solid #DCECE1; }
h1,h2,h3 { color:#123B2A !important; }
.sb-hero {
    background:linear-gradient(120deg,#0F6B3D,#1C9858);
    padding:2rem 2.2rem;
    border-radius:22px;
    color:white;
    margin-bottom:1.2rem;
    box-shadow:0 10px 28px #14532d20;
}
.sb-hero h1,.sb-hero p,.sb-hero span { color:white !important; }
.sb-eyebrow { font-size:.76rem; letter-spacing:.14em; font-weight:700; opacity:.85; }
.sb-card {
    background:white;
    border:1px solid #DFECE3;
    border-radius:18px;
    padding:1.2rem;
    min-height:145px;
    box-shadow:0 5px 18px #154b2e0b;
}
.sb-card h3 { margin-top:.3rem; }
.sb-muted { color:#64786B; font-size:.92rem; }
div.stButton > button, div.stDownloadButton > button {
    background:#16834A;
    color:white;
    border:0;
    border-radius:11px;
    font-weight:700;
    min-height:2.7rem;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    background:#11683B;
    color:white;
    border:0;
}
[data-testid="stMetric"] {
    background:white;
    border:1px solid #DFECE3;
    padding:1rem;
    border-radius:15px;
}
</style>
""", unsafe_allow_html=True)


FRESHNESS = [
    "Fit for Consumption (Safe)",
    "Unfit for Consumption (Spoiled / Risk Detected)"
]


# FOOD DETECTION MODEL
@st.cache_resource
def load_food_detector():
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.eval()
    categories = weights.meta["categories"]
    return model, categories


# FOOD QUALITY MODEL
class MultiTaskFoodModel(nn.Module):

    def __init__(self, num_cuisines=7, num_freshness=2):
        super().__init__()

        self.backbone = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT
        )

        in_features = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Identity()

        self.cuisine_head = nn.Linear(in_features, num_cuisines)
        self.freshness_head = nn.Linear(in_features, num_freshness)

    def forward(self, x):
        features = self.backbone(x)

        return (
            self.cuisine_head(features),
            self.freshness_head(features)
        )


@st.cache_resource
def load_quality_model():

    model = MultiTaskFoodModel()
    weights_path = "multitask_food_weights.pth"

    if os.path.exists(weights_path):
        try:
            state = torch.load(weights_path, map_location="cpu")

            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]

            model.load_state_dict(state, strict=False)

        except Exception:
            pass

    model.eval()
    return model


detector_model, imagenet_classes = load_food_detector()
quality_model = load_quality_model()


# IMAGE TRANSFORMATION
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# FOOD KEYWORDS
FOOD_KEYWORDS = {
    "food", "dish", "meal", "soup", "curry", "pizza", "burger",
    "bread", "fruit", "vegetable", "meat", "poultry", "chicken",
    "mutton", "fish", "seafood", "rice", "noodle", "pasta",
    "salad", "banana", "apple", "orange", "lemon", "broccoli",
    "cauliflower", "cabbage", "carrot", "potato", "mushroom",
    "egg", "pie", "sandwich", "hotdog", "bagel", "pretzel",
    "cookie", "cake", "tart", "burrito", "taco", "spaghetti",
    "potpie", "dough", "guacamole", "consomme", "trifle",
    "ice cream"
}


def verify_is_food(tensor_img):

    with torch.no_grad():
        logits = detector_model(tensor_img)
        probs = torch.softmax(logits, dim=1)[0]
        top_indices = torch.topk(probs, k=5).indices.tolist()

    for idx in top_indices:
        label = imagenet_classes[idx].lower().replace("_", " ")

        for kw in FOOD_KEYWORDS:
            if kw in label:
                return True, label

    detected_label = (
        imagenet_classes[top_indices[0]]
        .lower()
        .replace("_", " ")
    )

    return False, detected_label


# VISUAL DECAY ANALYSIS
def analyze_visual_decay(image_pil):

    img_rgb = np.array(
        image_pil.resize((128, 128))
    ).astype(np.float32) / 255.0

    r = img_rgb[:, :, 0]
    g = img_rgb[:, :, 1]
    b = img_rgb[:, :, 2]

    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)

    delta = cmax - cmin
    sat = np.where(cmax == 0, 0, delta / (cmax + 1e-6))

    avg_sat = float(np.mean(sat))

    decay_patches = np.sum(
        (cmax < 0.28) & (sat < 0.25)
    ) / (128 * 128)

    reasons = []
    spoilage_score = 0.0

    if decay_patches > 0.06:
        spoilage_score += 0.55
        reasons.append(
            "Concentrated discoloration or dark patches detected."
        )

    if avg_sat < 0.25:
        spoilage_score += 0.35
        reasons.append(
            "Low color saturation observed in the image."
        )

    return spoilage_score, reasons
