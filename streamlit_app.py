
import streamlit as st
import torch
import numpy as np
import io
import uuid
import datetime
from PIL import Image
from torchvision import models, transforms
from fpdf import FPDF

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SafeBite Food Safety Inspector",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- PREMIUM UI ----------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg,#F0F8F2,#FFFFFF);
    color: #183329;
}
[data-testid="stSidebar"] {
    background: #EAF5ED;
}
h1,h2,h3 {
    color: #14532D !important;
}
.hero {
    background: linear-gradient(120deg,#116B3A,#229957);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}
.hero h1,.hero p {
    color: white !important;
}
.card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #DCECE1;
    margin-bottom: 15px;
}
div.stButton > button,
div.stDownloadButton > button {
    background: #16834A;
    color: white;
    border-radius: 10px;
    border: none;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# ---------------- MODEL ----------------

@st.cache_resource
def load_model():
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    model.eval()
    return model, weights.meta["categories"]

try:
    model, categories = load_model()
    model_error = None
except Exception as e:
    model = None
    categories = []
    model_error = str(e)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

FOOD_WORDS = [
    "food", "pizza", "burger", "bread", "fruit",
    "vegetable", "meat", "chicken", "fish",
    "rice", "banana", "apple", "orange",
    "broccoli", "carrot", "potato", "egg",
    "sandwich", "cake", "soup", "pasta",
    "salad", "mushroom", "lemon"
]

def check_food(image):
    if model is None:
        return None, "Food detection model unavailable"

    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)[0]
        top = torch.topk(probs, 5)

    for index in top.indices.tolist():
        label = categories[index].lower().replace("_", " ")
        if any(word in label for word in FOOD_WORDS):
            return True, label

    return False, categories[top.indices[0]].replace("_", " ")

# ---------------- VISUAL ANALYSIS ----------------

def analyze_image(image):
    arr = np.array(image.resize((128, 128))).astype(
        np.float32
    ) / 255.0

    maximum = arr.max(axis=2)
    minimum = arr.min(axis=2)

    saturation = np.where(
        maximum == 0,
        0,
        (maximum - minimum) / (maximum + 1e-6)
    )

    dark_patches = np.mean(
        (maximum < 0.28) & (saturation < 0.25)
    )

    average_saturation = np.mean(saturation)

    reasons = []
    score = 0.0

    if dark_patches > 0.06:
        score += 0.55
        reasons.append("Dark or discoloured patches observed.")

    if average_saturation < 0.25:
        score += 0.35
        reasons.append("Low colour saturation observed.")

    return min(score, 1.0), reasons

# ---------------- PDF REPORT ----------------

def create_pdf(report, image):
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(20, 83, 45)
    pdf.cell(0, 15, "SAFEBITE FOOD INSPECTION REPORT",
             ln=True, align="C")

    pdf.ln(5)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(30, 30, 30)

    pdf.cell(0, 9, f"Audit ID: {report['id']}", ln=True)
    pdf.cell(0, 9, f"Date: {report['date']}", ln=True)
    pdf.cell(0, 9, f"Result: {report['result']}", ln=True)
    pdf.cell(0, 9, "Inspection Type: Visual Screening", ln=True)

    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Visual Observations", ln=True)

    pdf.set_font("Helvetica", "", 10)

    if report["reasons"]:
        for reason in report["reasons"]:
            pdf.multi_cell(0, 7, reason)
    else:
        pdf.multi_cell(0, 7, "No obvious visual warning detected.")

    pdf.ln(5)

    img_buffer = io.BytesIO()
    image.save(img_buffer, format="JPEG")
    img_buffer.seek(0)

    pdf.image(img_buffer, x=15, w=100)

    pdf.ln(8)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(
        0, 6,
        "Disclaimer: This is an AI-assisted visual screening "
        "report only. It cannot detect bacteria, toxins or "
        "confirm that food is safe to consume."
    )

    return bytes(pdf.output())

# ---------------- SESSION STATE ----------------

if "report" not in st.session_state:
    st.session_state.report = None

if "pdf" not in st.session_state:
    st.session_state.pdf = None

if "image" not in st.session_state:
    st.session_state.image = None

# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🛡️ SafeBite Food Safety Inspector</h1>
    <p>AI-Assisted Food Image Screening System</p>
</div>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🛡️ SafeBite")
    st.caption("FOOD SAFETY INSPECTOR")
    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Home",
            "Camera & Upload",
            "AI Result",
            "Reports",
            "About"
        ],
        format_func=lambda x: {
            "Home": "🏠 Home",
            "Camera & Upload": "📷 Camera & Upload",
            "AI Result": "🔬 AI Result",
            "Reports": "📄 Reports",
            "About": "ℹ️ About"
        }[x]
    )

    st.divider()
    st.caption("Developed by Rakesh Ghosh & Sayantan Chakraborty")

# ---------------- HOME PAGE ----------------

if page == "Home":

    st.title("Welcome to SafeBite")
    st.write(
        "Your smart workspace for AI-assisted food "
        "image screening."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="card">
        <h3>📷 Camera</h3>
        <p>Capture food images directly.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
        <h3>🔬 AI Analysis</h3>
        <p>Review visual screening results.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="card">
        <h3>📄 Reports</h3>
        <p>Download inspection reports.</p>
        </div>
        """, unsafe_allow_html=True)

    st.subheader("How to use SafeBite")

    st.markdown("""
    1. Open Camera & Upload.
    2. Capture or upload a food image.
    3. Click Inspect Food.
    4. View the result in AI Result.
    5. Download the PDF from Reports.
    """)

# ---------------- CAMERA PAGE ----------------

elif page == "Camera & Upload":

    st.title("📷 Camera & Upload")
    st.write("Capture a photo or upload an existing image.")

    camera_image = st.camera_input("Take a food photo")

    uploaded_image = st.file_uploader(
        "Or upload an image",
        type=["jpg", "jpeg", "png"]
    )

    selected_image = (
        camera_image if camera_image is not None
        else uploaded_image
    )

    if selected_image is not None:

        image = Image.open(selected_image).convert("RGB")

        st.image(
            image,
            caption="Selected Food Image",
            use_container_width=True
        )

        if st.button("🔍 Inspect Food", use_container_width=True):

            if model_error:
                st.error(
                    "AI model could not load. Check the "
                    "Streamlit logs and model download."
                )

            else:
                with st.spinner("Analyzing image..."):

                    is_food, detected_item = check_food(image)

                    if not is_food:
                        st.error(
                            f"Food image not identified. "
                            f"Detected: {detected_item}"
                        )

                    else:
                        score, reasons = analyze_image(image)

                        if score > 0.3:
                            result = "Visual Spoilage Risk"
                        else:
                            result = "No Obvious Visual Warning"

                        audit_id = str(uuid.uuid4())[:8].upper()

                        report = {
                            "id": audit_id,
                            "date": datetime.datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "result": result,
                            "score": score,
                            "reasons": reasons,
                            "detected": detected_item
                        }

                        st.session_state.report = report
                        st.session_state.image = image
                        st.session_state.pdf = create_pdf(
                            report, image
                        )

                        st.success(
                            "Inspection completed! Open AI Result "
                            "or Reports from the sidebar."
                        )

    else:
        st.info("Please take a photo or upload an image.")

# ---------------- AI RESULT PAGE ----------------

elif page == "AI Result":

    st.title("🔬 AI Inspection Result")

    report = st.session_state.report

    if report is None:
        st.info(
            "No result available. First inspect an image "
            "from Camera & Upload."
        )

    else:
        st.write(f"**Audit ID:** {report['id']}")
        st.write(f"**Date:** {report['date']}")
        st.write(f"**Detected category:** {report['detected']}")

        if report["score"] > 0.3:
            st.error("⚠️ Visual Spoilage Risk")
        else:
            st.success("✅ No Obvious Visual Warning")

        st.metric(
            "Visual Warning Score",
            f"{report['score'] * 100:.1f}%"
        )

        if report["reasons"]:
            st.subheader("Visual Observations")
            for reason in report["reasons"]:
                st.write("• " + reason)

        st.image(
            st.session_state.image,
            caption="Inspected Food Image",
            use_container_width=True
        )

        st.warning(
            "This is visual screening only. It cannot "
            "detect bacteria, toxins or guarantee food safety."
        )

# ---------------- REPORTS PAGE ----------------

elif page == "Reports":

    st.title("📄 Inspection Reports")

    report = st.session_state.report

    if report is None:
        st.info("No reports available yet.")

    else:
        st.subheader("Latest Inspection")

        st.write(f"**Audit ID:** {report['id']}")
        st.write(f"**Date:** {report['date']}")
        st.write(f"**Result:** {report['result']}")

        if report["reasons"]:
            st.subheader("Observations")
            for reason in report["reasons"]:
                st.write("• " + reason)

        st.image(
            st.session_state.image,
            caption="Inspection Sample",
            use_container_width=True
        )

        st.download_button(
            "⬇️ Download PDF Report",
            data=st.session_state.pdf,
            file_name=f"SafeBite_{report['id']}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    st.caption(
        "Reports are currently stored in the active session. "
        "Permanent database storage is not enabled."
    )

# ---------------- ABOUT PAGE ----------------

elif page == "About":

    st.title("ℹ️ About SafeBite")

    st.write("""
    SafeBite Food Safety Inspector is an AI-assisted
    food image screening application.

    **Features**
    - Camera capture
    - Image upload
    - Food image classification
    - Visual discoloration screening
    - PDF inspection reports

    **Developers:**
    Rakesh Ghosh & Sayantan Chakraborty
    """)

    st.warning(
        "SafeBite is not a laboratory test or certified "
        "food-safety assessment."
    )

# ---------------- FOOTER ----------------

st.divider()
st.caption(
    "© SafeBite Food Safety Inspector | AI-assisted visual screening"
)
