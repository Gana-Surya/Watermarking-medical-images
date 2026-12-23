
from pathlib import Path
import io
import traceback

import streamlit as st
import numpy as np
import cv2
import pywt
import torch
import torch.nn.functional as F

from PIL import Image
from scipy.fft import dctn, idctn
from skimage.metrics import structural_similarity


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent

SRC_DIR = PROJECT_DIR / "src"

MODEL_PATH = PROJECT_DIR / "models" / "brain_mri_cnn.pth"

DATA_DIR = PROJECT_DIR / "data" / "processed_mri" / "Testing"

OUTPUT_DIR = PROJECT_DIR / "outputs"

CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]

IMAGE_SIZE = 224

BLOCK_SIZE = 4

EMBED_STRENGTH = 12.0

BRAIN_THRESHOLD = 0.80

WATERMARK_SIZE = (32, 32)

RANDOM_SEED = 42

COEFFICIENTS = [
    (0, 1),
    (1, 0),
    (1, 1)
]

DEVICE = torch.device("cpu")

torch.set_num_threads(4)


# =========================================================
# 2. STREAMLIT PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Explainable Medical Watermarking",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 3. THEME-AWARE CUSTOM STYLING
# =========================================================

# Use Streamlit's active theme variables instead of hard-coded dark
# colors. These variables follow the Light/Dark theme selected in
# Streamlit Settings, so the same UI remains readable in both modes.

st.markdown("""
<style>
/* App canvas and page spacing */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--background-color);
    color: var(--text-color);
}

.block-container {
    padding-top: 1.8rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Sidebar: use the theme's secondary surface and force readable text */
[data-testid="stSidebar"] {
    background: var(--secondary-background-color);
    border-right: 1px solid color-mix(
        in srgb, var(--text-color) 14%, transparent
    );
}

[data-testid="stSidebar"] > div:first-child {
    background: var(--secondary-background-color);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] small {
    color: var(--text-color);
    opacity: 1;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
    font-size: 0.96rem;
    font-weight: 700;
    margin-top: 1.15rem;
}

/* Main headings */
.main-title {
    font-size: clamp(1.8rem, 3vw, 2.25rem);
    line-height: 1.2;
    font-weight: 800;
    color: var(--primary-color);
    margin-bottom: 0.35rem;
}

.subtitle {
    font-size: 0.98rem;
    color: var(--text-color);
    opacity: 0.78;
    margin-bottom: 1.5rem;
}

.section-title {
    font-size: 1.35rem;
    font-weight: 750;
    color: var(--primary-color);
    margin-top: 1.25rem;
    margin-bottom: 0.85rem;
}

/* Metric surfaces */
.metric-card {
    background: var(--secondary-background-color);
    border: 1px solid color-mix(
        in srgb, var(--text-color) 15%, transparent
    );
    border-radius: 12px;
    padding: 18px;
    text-align: center;
}

.metric-value {
    font-size: 1.7rem;
    font-weight: 750;
    color: var(--primary-color);
}

.metric-label {
    font-size: 0.82rem;
    color: var(--text-color);
    opacity: 0.8;
}

/* Buttons */
div.stButton > button,
div.stDownloadButton > button {
    border-radius: 9px;
    min-height: 44px;
    font-weight: 650;
    transition: filter 0.15s ease, transform 0.15s ease;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    filter: brightness(1.08);
    transform: translateY(-1px);
}

/* Inputs and selection controls */
[data-testid="stFileUploader"],
[data-testid="stSelectbox"],
[data-testid="stRadio"],
[data-testid="stTextInput"],
[data-testid="stNumberInput"] {
    color: var(--text-color);
}

[data-testid="stFileUploader"] section {
    background: var(--secondary-background-color);
    border: 1px dashed color-mix(
        in srgb, var(--text-color) 30%, transparent
    );
    border-radius: 10px;
}

[data-testid="stFileUploader"] section,
[data-testid="stFileUploader"] section * {
    color: var(--text-color);
}

[data-testid="stFileUploader"] button {
    border-radius: 8px;
}

/* Keep form labels and radio/select text legible */
.stRadio label,
.stSelectbox label,
.stFileUploader label,
[data-testid="stWidgetLabel"] {
    color: var(--text-color);
}

/* Alerts, expanders, tables and charts use theme-aware surfaces */
[data-testid="stAlert"] {
    border-radius: 10px;
}

[data-testid="stExpander"] {
    border-color: color-mix(
        in srgb, var(--text-color) 18%, transparent
    );
    border-radius: 10px;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    color: var(--text-color);
}

/* Images and result sections */
[data-testid="stImage"] img {
    border-radius: 8px;
}

hr {
    border-color: color-mix(
        in srgb, var(--text-color) 16%, transparent
    );
}

/* Footer */
.footer-text {
    text-align: center;
    color: var(--text-color);
    opacity: 0.68;
    font-size: 0.82rem;
    line-height: 1.7;
}

/* Small-screen layout */
@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .main-title {
        font-size: 1.65rem;
    }

    .section-title {
        font-size: 1.18rem;
    }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. IMPORT EXISTING PROJECT MODULES
# =========================================================

try:

    from src.gradcam import BrainTumorCNN, GradCAM

    from src.brain_mask import process_brain_mask

    from src.roi_generation import generate_roi_mask

    IMPORT_ERROR = None

except Exception as error:

    IMPORT_ERROR = str(error)


# =========================================================
# 5. HEADER
# =========================================================

st.markdown(
    '<div class="main-title">🧠 Explainable Medical Image Watermarking</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered Brain MRI Classification, Explainability '
    'and DWT-DCT Watermark Protection'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =========================================================
# 6. SIDEBAR
# =========================================================

with st.sidebar:

    st.title("🧠 Navigation")

    st.markdown("### Project Modules")

    st.markdown("""
    - MRI Image Input
    - CNN Classification
    - Grad-CAM Explainability
    - Brain Mask Generation
    - ROI Generation
    - Watermark Embedding
    - Watermark Extraction
    - Watermark Verification
    - Performance Evaluation
    - Attack Simulation & Robustness
    """)

    st.divider()

    st.markdown("### System Information")

    st.write("Framework: Streamlit")

    st.write("CNN: PyTorch")

    st.write("Explainability: Grad-CAM")

    st.write("Watermarking: DWT-DCT")

    st.write("Image size: 224 × 224")

    st.write("Device: CPU")

    st.divider()

    st.caption(
        "Research prototype. Not intended for clinical diagnosis."
    )


# =========================================================
# 7. MRI INPUT
# =========================================================

st.markdown(
    '<div class="section-title">1. MRI Image Selection</div>',
    unsafe_allow_html=True
)

input_method = st.radio(
    "Select MRI input method",
    [
        "Upload New MRI",
        "Choose Existing Dataset Image"
    ],
    horizontal=True
)

selected_image = None
image_name = None

if input_method == "Upload New MRI":

    uploaded_file = st.file_uploader(
        "Upload brain MRI image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:

        try:

            selected_image = Image.open(
                io.BytesIO(uploaded_file.getvalue())
            ).convert("L")

            image_name = Path(
                uploaded_file.name
            ).stem

        except Exception as error:

            st.error(f"Invalid image: {error}")


else:

    class_name = st.selectbox(
        "Select MRI class",
        CLASSES
    )

    class_folder = DATA_DIR / class_name

    if class_folder.exists():

        image_files = sorted(
            list(class_folder.glob("*.png")) +
            list(class_folder.glob("*.jpg")) +
            list(class_folder.glob("*.jpeg"))
        )

        if image_files:

            selected_path = st.selectbox(
                "Select MRI image",
                image_files,
                format_func=lambda x: x.name
            )

            selected_image = Image.open(
                selected_path
            ).convert("L")

            image_name = selected_path.stem

        else:

            st.warning("No images found in this folder.")

    else:

        st.error(f"Dataset folder not found: {class_folder}")


# =========================================================
# 8. DISPLAY ORIGINAL MRI
# =========================================================

if selected_image is not None:

    original = np.array(
        selected_image.resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        ),
        dtype=np.uint8
    )

    st.success("MRI image loaded successfully.")

    col1, col2 = st.columns([1, 1])

    with col1:

        st.image(
            original,
            caption="Original MRI",
            use_container_width=True
        )

    with col2:

        st.markdown("### Image Information")

        st.write("Image name:", image_name)

        st.write("Dimensions:", original.shape)

        st.write("Image format: Grayscale")

        st.write("Data type:", original.dtype)

    st.divider()


# =========================================================
# 9. LOAD CNN MODEL
# =========================================================

@st.cache_resource
def load_cnn_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"CNN model not found: {MODEL_PATH}"
        )

    model = BrainTumorCNN(num_classes=4)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint["model_state_dict"]

    else:

        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)

    model.eval()

    return model


# =========================================================
# 10. CNN CLASSIFICATION AND GRAD-CAM
# =========================================================

def run_classification_and_gradcam(model, image):

    image_tensor = torch.from_numpy(
        image.astype(np.float32) / 255.0
    ).unsqueeze(0).unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    # CNN prediction

    model.eval()

    with torch.no_grad():

        output = model(image_tensor)

        probabilities = torch.softmax(
            output,
            dim=1
        )[0].cpu().numpy()

    predicted_class = int(np.argmax(probabilities))

    confidence = float(
        probabilities[predicted_class] * 100
    )

    # Grad-CAM

    target_layer = model.features[12]

    gradcam = GradCAM(
        model,
        target_layer
    )

    try:

        heatmap, _, _ = gradcam.generate(
            image_tensor,
            target_class=predicted_class
        )

    finally:

        gradcam.remove_hooks()

    heatmap = cv2.resize(
        heatmap.astype(np.float32),
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    heatmap = np.clip(
        heatmap,
        0,
        1
    )

    heatmap_uint8 = np.uint8(
        heatmap * 255
    )

    colored = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored = cv2.cvtColor(
        colored,
        cv2.COLOR_BGR2RGB
    )

    original_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2RGB
    )

    overlay = cv2.addWeighted(
        original_rgb,
        0.6,
        colored,
        0.4,
        0
    )

    return {
        "predicted_class": CLASSES[predicted_class],
        "confidence": confidence,
        "probabilities": probabilities,
        "heatmap": heatmap,
        "overlay": overlay
    }


# =========================================================
# 11. WATERMARK EMBEDDING
# =========================================================

def embed_watermark(mri, roi, brain, watermark):

    height, width = mri.shape

    if height % BLOCK_SIZE or width % BLOCK_SIZE:

        raise ValueError(
            "MRI dimensions must be divisible by block size."
        )

    if roi.shape != mri.shape or brain.shape != mri.shape:

        raise ValueError("Mask dimensions do not match MRI.")

    roi = (roi > 0).astype(np.uint8)

    brain = (brain > 0).astype(np.uint8)

    bits = watermark.flatten()

    total_bits = len(bits)

    eligible_blocks = 0

    for y in range(0, height, BLOCK_SIZE):

        for x in range(0, width, BLOCK_SIZE):

            rb = roi[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            bb = brain[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            if np.any(rb):
                continue

            if np.mean(bb) < BRAIN_THRESHOLD:
                continue

            eligible_blocks += 1

    capacity = eligible_blocks * len(COEFFICIENTS)

    required_blocks = int(
        np.ceil(total_bits / len(COEFFICIENTS))
    )

    if capacity < total_bits:

        raise RuntimeError(
            f"Insufficient embedding capacity. "
            f"Available: {capacity}, Required: {total_bits}."
        )

    watermarked = mri.astype(np.float32).copy()

    embedded = 0

    used_blocks = 0

    for y in range(0, height, BLOCK_SIZE):

        for x in range(0, width, BLOCK_SIZE):

            if embedded >= total_bits:
                break

            rb = roi[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            bb = brain[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            if np.any(rb):
                continue

            if np.mean(bb) < BRAIN_THRESHOLD:
                continue

            block = watermarked[
                y:y+BLOCK_SIZE,
                x:x+BLOCK_SIZE
            ]

            LL, (LH, HL, HH) = pywt.dwt2(
                block,
                "haar"
            )

            transformed = dctn(
                LL,
                norm="ortho"
            )

            used_blocks += 1

            for cy, cx in COEFFICIENTS:

                if embedded >= total_bits:
                    break

                bit = int(bits[embedded])

                coefficient = transformed[cy, cx]

                q = int(
                    np.round(
                        coefficient / EMBED_STRENGTH
                    )
                )

                if q % 2 != bit:

                    lower = q - 1
                    upper = q + 1

                    if abs(
                        coefficient - lower * EMBED_STRENGTH
                    ) <= abs(
                        coefficient - upper * EMBED_STRENGTH
                    ):

                        q = lower

                    else:

                        q = upper

                transformed[cy, cx] = (
                    q * EMBED_STRENGTH
                )

                embedded += 1

            modified_LL = idctn(
                transformed,
                norm="ortho"
            )

            reconstructed = pywt.idwt2(
                (
                    modified_LL,
                    (LH, HL, HH)
                ),
                "haar"
            )

            watermarked[
                y:y+BLOCK_SIZE,
                x:x+BLOCK_SIZE
            ] = reconstructed[:BLOCK_SIZE, :BLOCK_SIZE]

        if embedded >= total_bits:
            break

    if embedded != total_bits:

        raise RuntimeError(
            f"Embedding incomplete: {embedded}/{total_bits}"
        )

    watermarked = np.clip(
        np.round(watermarked),
        0,
        255
    ).astype(np.uint8)

    return watermarked, {
        "capacity": capacity,
        "required_blocks": required_blocks,
        "used_blocks": used_blocks,
        "embedded_bits": embedded
    }


# =========================================================
# 12. WATERMARK EXTRACTION
# =========================================================

def extract_watermark(watermarked, roi, brain):

    roi = (roi > 0).astype(np.uint8)

    brain = (brain > 0).astype(np.uint8)

    bits = []

    for y in range(
        0,
        watermarked.shape[0] - BLOCK_SIZE + 1,
        BLOCK_SIZE
    ):

        for x in range(
            0,
            watermarked.shape[1] - BLOCK_SIZE + 1,
            BLOCK_SIZE
        ):

            if len(bits) >= np.prod(WATERMARK_SIZE):
                break

            rb = roi[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            bb = brain[y:y+BLOCK_SIZE, x:x+BLOCK_SIZE]

            if np.any(rb):
                continue

            if np.mean(bb) < BRAIN_THRESHOLD:
                continue

            block = watermarked[
                y:y+BLOCK_SIZE,
                x:x+BLOCK_SIZE
            ].astype(np.float32)

            LL, _ = pywt.dwt2(
                block,
                "haar"
            )

            transformed = dctn(
                LL,
                norm="ortho"
            )

            for cy, cx in COEFFICIENTS:

                if len(bits) >= np.prod(WATERMARK_SIZE):
                    break

                q = int(
                    np.round(
                        transformed[cy, cx] / EMBED_STRENGTH
                    )
                )

                bits.append(q % 2)

        if len(bits) >= np.prod(WATERMARK_SIZE):
            break

    if len(bits) != np.prod(WATERMARK_SIZE):

        raise RuntimeError(
            f"Extraction incomplete: {len(bits)}/"
            f"{np.prod(WATERMARK_SIZE)}"
        )

    return np.asarray(
        bits,
        dtype=np.uint8
    ).reshape(WATERMARK_SIZE)


# =========================================================
# 13. EVALUATION
# =========================================================

def evaluate_results(original, watermarked, original_wm, extracted_wm):

    difference = (
        original.astype(np.float64)
        - watermarked.astype(np.float64)
    )

    mse = float(
        np.mean(difference ** 2)
    )

    if mse == 0:

        psnr = float("inf")

    else:

        psnr = float(
            10 * np.log10((255 ** 2) / mse)
        )

    ssim = float(
        structural_similarity(
            original,
            watermarked,
            data_range=255
        )
    )

    w1 = original_wm.flatten().astype(np.float64)

    w2 = extracted_wm.flatten().astype(np.float64)

    denominator = np.sqrt(
        np.sum(w1 ** 2) * np.sum(w2 ** 2)
    )

    if denominator == 0:

        nc = (
            1.0
            if np.array_equal(w1, w2)
            else 0.0
        )

    else:

        nc = float(
            np.sum(w1 * w2) / denominator
        )

    matching = int(
        np.sum(original_wm == extracted_wm)
    )

    total = int(original_wm.size)

    incorrect = total - matching

    accuracy = matching / total * 100

    ber = incorrect / total * 100

    return {
        "MSE": mse,
        "PSNR": psnr,
        "SSIM": ssim,
        "NC": nc,
        "Total Bits": total,
        "Matching Bits": matching,
        "Incorrect Bits": incorrect,
        "Bit Accuracy": accuracy,
        "BER": ber
    }


# =========================================================
# 14. SAVE OUTPUTS
# =========================================================

def save_results(
    run_dir,
    original,
    heatmap,
    overlay,
    brain_mask,
    roi_mask,
    watermark,
    watermarked,
    extracted
):

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    cv2.imwrite(
        str(run_dir / "original_mri.png"),
        original
    )

    np.save(
        run_dir / "gradcam_heatmap.npy",
        heatmap
    )

    cv2.imwrite(
        str(run_dir / "gradcam_overlay.png"),
        overlay
    )

    cv2.imwrite(
        str(run_dir / "brain_mask.png"),
        brain_mask
    )

    np.save(
        run_dir / "roi_mask.npy",
        roi_mask
    )

    cv2.imwrite(
        str(run_dir / "roi_mask.png"),
        roi_mask * 255
    )

    np.save(
        run_dir / "binary_watermark.npy",
        watermark
    )

    cv2.imwrite(
        str(run_dir / "binary_watermark.png"),
        watermark * 255
    )

    cv2.imwrite(
        str(run_dir / "watermarked_mri.png"),
        watermarked
    )

    np.save(
        run_dir / "extracted_watermark.npy",
        extracted
    )

    cv2.imwrite(
        str(run_dir / "extracted_watermark.png"),
        extracted * 255
    )


# =========================================================
# 15. COMPLETE AUTOMATIC PIPELINE
# =========================================================

def run_complete_pipeline(image, image_name):

    if IMPORT_ERROR is not None:

        raise ImportError(
            "Could not import project modules: "
            + IMPORT_ERROR
        )

    run_dir = (
        OUTPUT_DIR / "streamlit_runs" / image_name
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    progress = st.progress(0)

    status = st.empty()

    # -----------------------------------------
    # STEP 1: SAVE SELECTED IMAGE
    # -----------------------------------------

    status.info("Step 1/8: Preparing MRI image...")

    original = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    image_path = run_dir / "input_mri.png"

    cv2.imwrite(
        str(image_path),
        original
    )

    progress.progress(5)

    # -----------------------------------------
    # STEP 2: CNN + GRAD-CAM
    # -----------------------------------------

    status.info("Step 2/8: Running CNN and Grad-CAM...")

    model = load_cnn_model()

    classification = run_classification_and_gradcam(
        model,
        original
    )

    heatmap = classification["heatmap"]

    progress.progress(20)

    # -----------------------------------------
    # STEP 3: BRAIN MASK
    # -----------------------------------------

    status.info("Step 3/8: Generating brain mask...")

    brain_results = process_brain_mask(
        image_input=original,
        image_name=image_name,
        save=False
    )

    brain_mask = brain_results["brain_mask"]

    progress.progress(35)

    # -----------------------------------------
    # STEP 4: ROI GENERATION
    # -----------------------------------------

    status.info("Step 4/8: Generating ROI mask...")

    roi_mask, threshold, roi_ratio = generate_roi_mask(
        heatmap,
        image_path
    )

    if roi_mask is None:

        raise RuntimeError(
            "ROI generation failed. "
            "The Grad-CAM heatmap or foreground mask may be invalid."
        )

    roi_mask = (
        roi_mask > 0
    ).astype(np.uint8)

    progress.progress(50)

    # -----------------------------------------
    # STEP 5: GENERATE WATERMARK
    # -----------------------------------------

    status.info("Step 5/8: Generating binary watermark...")

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    watermark = rng.integers(
        0,
        2,
        size=WATERMARK_SIZE,
        dtype=np.uint8
    )

    progress.progress(55)

    # -----------------------------------------
    # STEP 6: EMBEDDING
    # -----------------------------------------

    status.info("Step 6/8: Embedding watermark using DWT-DCT...")

    watermarked, embedding_info = embed_watermark(
        original,
        roi_mask,
        brain_mask,
        watermark
    )

    progress.progress(70)

    # -----------------------------------------
    # STEP 7: EXTRACTION
    # -----------------------------------------

    status.info("Step 7/8: Extracting watermark...")

    extracted = extract_watermark(
        watermarked,
        roi_mask,
        brain_mask
    )

    progress.progress(80)

    # -----------------------------------------
    # STEP 8: VERIFICATION + EVALUATION
    # -----------------------------------------

    status.info("Step 8/8: Verifying and evaluating watermark...")

    verification = np.array_equal(
        watermark,
        extracted
    )

    metrics = evaluate_results(
        original,
        watermarked,
        watermark,
        extracted
    )

    # ROI preservation
    roi_pixels_unchanged = np.array_equal(
        original[roi_mask == 1],
        watermarked[roi_mask == 1]
    )

    # Save results
    save_results(
        run_dir,
        original,
        heatmap,
        classification["overlay"],
        brain_mask,
        roi_mask,
        watermark,
        watermarked,
        extracted
    )

    # Save metrics
    import pandas as pd

    pd.DataFrame([metrics]).to_csv(
        run_dir / "evaluation.csv",
        index=False
    )

    progress.progress(100)

    status.success(
        "Complete MRI watermarking workflow finished!"
    )

    return {
        "classification": classification,
        "original": original,
        "heatmap": heatmap,
        "overlay": classification["overlay"],
        "brain_mask": brain_mask,
        "roi_mask": roi_mask,
        "roi_ratio": roi_ratio,
        "watermark": watermark,
        "watermarked": watermarked,
        "extracted": extracted,
        "verification": verification,
        "roi_unchanged": roi_pixels_unchanged,
        "metrics": metrics,
        "embedding_info": embedding_info,
        "output_dir": str(run_dir)
    }


# =========================================================
# 16. RUN PIPELINE BUTTON
# =========================================================

if selected_image is not None:

    st.markdown(
        '<div class="section-title">2. Execute Complete Workflow</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "🚀 Run Complete MRI Analysis",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Processing MRI through the complete pipeline..."
            ):

                results = run_complete_pipeline(
                    original,
                    image_name
                )

                st.session_state["results"] = results
                st.session_state["results_image_name"] = image_name
                st.session_state["atk_mri_source"] = "Current Analyzed MRI (from Step 2)"
                st.session_state.pop("atk_single_results", None)
                st.session_state.pop("atk_all_results", None)

            st.success(
                "All pipeline stages completed successfully!"
            )

        except Exception as error:

            st.error(
                f"Pipeline execution failed: {error}"
            )

            with st.expander("Technical error details"):

                st.code(
                    traceback.format_exc()
                )


# =========================================================
# 17. DISPLAY RESULTS
# =========================================================

if "results" in st.session_state:

    results = st.session_state["results"]

    st.divider()

    st.markdown(
        '<div class="section-title">3. CNN Classification Results</div>',
        unsafe_allow_html=True
    )

    classification = results["classification"]

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Class",
            classification["predicted_class"].upper()
        )

    with col2:

        st.metric(
            "Prediction Confidence",
            f"{classification['confidence']:.2f}%"
        )

    probability_data = {
        name: float(probability * 100)
        for name, probability in zip(
            CLASSES,
            classification["probabilities"]
        )
    }

    st.markdown("#### Class Probabilities")

    st.bar_chart(
        probability_data,
        horizontal=True
    )

    st.divider()

    # -----------------------------------------
    # GRAD-CAM
    # -----------------------------------------

    st.markdown(
        '<div class="section-title">4. Grad-CAM Explainability</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.image(
            results["original"],
            caption="Original MRI",
            use_container_width=True
        )

    with c2:

        st.image(
            results["heatmap"],
            caption="Grad-CAM Heatmap",
            clamp=True,
            use_container_width=True
        )

    with c3:

        st.image(
            results["overlay"],
            caption="Grad-CAM Overlay",
            use_container_width=True
        )

    st.divider()

    # -----------------------------------------
    # BRAIN MASK + ROI
    # -----------------------------------------

    st.markdown(
        '<div class="section-title">5. Brain Mask and ROI Generation</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.image(
            results["original"],
            caption="Original MRI",
            use_container_width=True
        )

    with c2:

        st.image(
            results["brain_mask"],
            caption="Brain Mask",
            use_container_width=True
        )

    with c3:

        st.image(
            results["roi_mask"] * 255,
            caption="ROI Mask",
            use_container_width=True
        )

    st.metric(
        "ROI Area",
        f"{results['roi_ratio'] * 100:.2f}%"
    )

    st.divider()

    # -----------------------------------------
    # WATERMARKING
    # -----------------------------------------

    st.markdown(
        '<div class="section-title">6. Watermark Embedding and Extraction</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.image(
            results["watermark"] * 255,
            caption="Original Binary Watermark",
            use_container_width=True
        )

    with c2:

        st.image(
            results["extracted"] * 255,
            caption="Extracted Binary Watermark",
            use_container_width=True
        )

    c1, c2 = st.columns(2)

    with c1:

        st.image(
            results["original"],
            caption="Original MRI",
            use_container_width=True
        )

    with c2:

        st.image(
            results["watermarked"],
            caption="Watermarked MRI",
            use_container_width=True
        )

    embedding = results["embedding_info"]

    st.markdown("#### Embedding Information")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Available Capacity",
        embedding["capacity"]
    )

    c2.metric(
        "Required Bits",
        embedding["embedded_bits"]
    )

    c3.metric(
        "Blocks Used",
        embedding["used_blocks"]
    )

    st.divider()

    # -----------------------------------------
    # VERIFICATION
    # -----------------------------------------

    st.markdown(
        '<div class="section-title">7. Watermark Verification</div>',
        unsafe_allow_html=True
    )

    if results["verification"]:

        st.success(
            "SUCCESS: Original and extracted watermarks match perfectly."
        )

    else:

        st.warning(
            "Watermark recovery contains bit errors."
        )

    st.write(
        "ROI pixels unchanged:",
        "Yes" if results["roi_unchanged"] else "No"
    )

    st.divider()

    # -----------------------------------------
    # EVALUATION METRICS
    # -----------------------------------------

    st.markdown(
        '<div class="section-title">8. Performance Evaluation</div>',
        unsafe_allow_html=True
    )

    metrics = results["metrics"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "PSNR",
        f"{metrics['PSNR']:.2f} dB"
    )

    c2.metric(
        "SSIM",
        f"{metrics['SSIM']:.5f}"
    )

    c3.metric(
        "NC",
        f"{metrics['NC']:.5f}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Bit Accuracy",
        f"{metrics['Bit Accuracy']:.2f}%"
    )

    c2.metric(
        "Bit Error Rate",
        f"{metrics['BER']:.2f}%"
    )

    c3.metric(
        "MSE",
        f"{metrics['MSE']:.6f}"
    )

    st.markdown("#### Complete Evaluation Report")

    st.dataframe(
        {
            "Metric": list(metrics.keys()),
            "Value": list(metrics.values())
        },
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # -----------------------------------------
    # DOWNLOAD OUTPUTS
    # -----------------------------------------

    st.markdown(
        '<div class="section-title">9. Download Results</div>',
        unsafe_allow_html=True
    )

    run_dir = Path(
        results["output_dir"]
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        with open(
            run_dir / "watermarked_mri.png",
            "rb"
        ) as file:

            st.download_button(
                "Download Watermarked MRI",
                file,
                file_name="watermarked_mri.png",
                mime="image/png"
            )

    with col2:

        with open(
            run_dir / "extracted_watermark.png",
            "rb"
        ) as file:

            st.download_button(
                "Download Extracted Watermark",
                file,
                file_name="extracted_watermark.png",
                mime="image/png"
            )

    with col3:

        with open(
            run_dir / "evaluation.csv",
            "rb"
        ) as file:

            st.download_button(
                "Download Evaluation CSV",
                file,
                file_name="evaluation.csv",
                mime="text/csv"
            )

    st.info(
        f"All generated files are saved in: {run_dir}"
    )

else:

    st.info(
        "Select an MRI image and click "
        "'Run Complete MRI Analysis' to begin."
    )


# =========================================================
# 17B. ATTACK SIMULATION & ROBUSTNESS ANALYSIS
# =========================================================

st.divider()

st.markdown(
    '<div class="section-title">10. Attack Simulation & Robustness Analysis</div>',
    unsafe_allow_html=True
)

st.caption(
    "Every attack runs independently on a copy of the watermarked MRI. "
    "Original MRI, watermarked MRI, and original watermark are never modified. "
    "Watermark extraction reuses the existing src/extract_watermark.py algorithm."
)

try:
    from attack_simulation import (
        ATTACK_PARAMS,
        DEFAULT_BER_THRESHOLD_PCT,
        DEFAULT_NC_THRESHOLD,
        GEOMETRIC_ATTACKS,
        PARAM_LABELS,
        evaluate_all_attacks_on_image,
        evaluate_single_attack,
        format_param,
        results_to_dataframe,
    )
    ATTACK_IMPORT_ERROR = None
except Exception as _atk_err:
    ATTACK_IMPORT_ERROR = str(_atk_err)

if ATTACK_IMPORT_ERROR is not None:
    st.error(f"Could not import attack_simulation.py: {ATTACK_IMPORT_ERROR}")
else:
    has_pipeline_results = "results" in st.session_state
    atk_source_options = (
        ["Current Analyzed MRI (from Step 2)", "Select Dataset MRI & Prepare"]
        if has_pipeline_results
        else ["Select Dataset MRI & Prepare"]
    )
    atk_source = st.radio(
        "MRI source for attack simulation",
        atk_source_options,
        horizontal=True,
        key="atk_mri_source",
    )

    atk_bundle = None
    if atk_source == "Current Analyzed MRI (from Step 2)" and has_pipeline_results:
        r = st.session_state["results"]
        atk_bundle = {
            "name": st.session_state.get("results_image_name", image_name or "current_mri"),
            "original": r["original"].copy(),
            "watermarked": r["watermarked"].copy(),
            "roi_mask": r["roi_mask"].copy(),
            "brain_mask": r["brain_mask"].copy(),
            "watermark": r["watermark"].copy(),
            "baseline_metrics": dict(r["metrics"]),
        }
    else:
        col_c1, col_c2, col_c3 = st.columns([1, 1.5, 1])
        with col_c1:
            atk_class = st.selectbox("Class", CLASSES, key="atk_ds_class")
        atk_folder = DATA_DIR / atk_class
        atk_files = (
            sorted(
                list(atk_folder.glob("*.png"))
                + list(atk_folder.glob("*.jpg"))
                + list(atk_folder.glob("*.jpeg"))
            )
            if atk_folder.exists()
            else []
        )
        with col_c2:
            atk_selected_path = (
                st.selectbox(
                    "Dataset MRI image",
                    atk_files,
                    format_func=lambda p: p.name,
                    key="atk_ds_file",
                )
                if atk_files
                else None
            )
        with col_c3:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            prepare_clicked = st.button(
                "Prepare MRI for Attacks",
                use_container_width=True,
                key="atk_prepare_btn",
                disabled=atk_selected_path is None,
            )

        if prepare_clicked and atk_selected_path is not None:
            try:
                with st.spinner("Running existing pipeline to embed watermark for attack testing..."):
                    pil_img = Image.open(atk_selected_path).convert("L")
                    arr_img = np.array(pil_img.resize((IMAGE_SIZE, IMAGE_SIZE)), dtype=np.uint8)
                    prep_results = run_complete_pipeline(arr_img, atk_selected_path.stem)
                    st.session_state["atk_prepared_bundle"] = {
                        "name": atk_selected_path.stem,
                        "original": prep_results["original"].copy(),
                        "watermarked": prep_results["watermarked"].copy(),
                        "roi_mask": prep_results["roi_mask"].copy(),
                        "brain_mask": prep_results["brain_mask"].copy(),
                        "watermark": prep_results["watermark"].copy(),
                        "baseline_metrics": dict(prep_results["metrics"]),
                    }
                    st.session_state.pop("atk_single_results", None)
                    st.session_state.pop("atk_all_results", None)
                st.success(f"Prepared {atk_selected_path.stem} for attack simulation.")
            except Exception as _prep_err:
                st.error(f"Could not prepare MRI (likely capacity/mask failure): {_prep_err}")

        if "atk_prepared_bundle" in st.session_state:
            atk_bundle = st.session_state["atk_prepared_bundle"]

    if atk_bundle is None:
        st.info(
            "Run the complete workflow above or select a dataset MRI and click "
            "'Prepare MRI for Attacks' to enable attack simulation."
        )
    else:
        st.success(
            f"Active watermarked MRI: **{atk_bundle['name']}** | "
            f"Baseline SSIM: **{atk_bundle['baseline_metrics']['SSIM']:.5f}** | "
            f"Baseline BER: **{atk_bundle['baseline_metrics']['BER']:.2f}%** | "
            f"Baseline NC: **{atk_bundle['baseline_metrics']['NC']:.5f}**"
        )

        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.4, 1.2, 1.0, 1.0])
        with ctrl1:
            selected_attack = st.selectbox(
                "Attack type",
                list(ATTACK_PARAMS.keys()),
                key="atk_type_select",
            )
        with ctrl2:
            severity_options = ATTACK_PARAMS[selected_attack]
            selected_param = st.selectbox(
                f"Severity ({PARAM_LABELS[selected_attack]})",
                severity_options,
                format_func=lambda v: format_param(selected_attack, v),
                key="atk_param_select",
            )
        with ctrl3:
            nc_thr = st.number_input(
                "NC verify threshold",
                min_value=0.10,
                max_value=1.00,
                value=float(DEFAULT_NC_THRESHOLD),
                step=0.05,
                key="atk_nc_thr",
            )
        with ctrl4:
            ber_thr = st.number_input(
                "Max BER (%) threshold",
                min_value=0.0,
                max_value=50.0,
                value=float(DEFAULT_BER_THRESHOLD_PCT),
                step=5.0,
                key="atk_ber_thr",
            )

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            apply_btn = st.button(
                "Apply Attack",
                use_container_width=True,
                key="atk_apply_btn",
            )
        with btn_col2:
            run_all_btn = st.button(
                "Run All Attacks",
                use_container_width=True,
                key="atk_run_all_btn",
            )

        if apply_btn:
            try:
                single_res = evaluate_single_attack(
                    original_mri=atk_bundle["original"],
                    watermarked_mri=atk_bundle["watermarked"],
                    roi_mask=atk_bundle["roi_mask"],
                    brain_mask=atk_bundle["brain_mask"],
                    original_watermark=atk_bundle["watermark"],
                    attack_type=selected_attack,
                    param=selected_param,
                    include_aligned=(selected_attack in GEOMETRIC_ATTACKS),
                    nc_threshold=float(nc_thr),
                    ber_threshold_pct=float(ber_thr),
                )
                st.session_state["atk_single_results"] = single_res
                st.session_state["atk_single_meta"] = {
                    "name": atk_bundle["name"],
                    "attack": selected_attack,
                    "param": selected_param,
                }
            except Exception as _err:
                st.error(f"Attack evaluation failed: {_err}")

        if run_all_btn:
            try:
                with st.spinner("Running all 6 attacks across all configured severity levels..."):
                    all_res = evaluate_all_attacks_on_image(
                        original_mri=atk_bundle["original"],
                        watermarked_mri=atk_bundle["watermarked"],
                        roi_mask=atk_bundle["roi_mask"],
                        brain_mask=atk_bundle["brain_mask"],
                        original_watermark=atk_bundle["watermark"],
                        include_baseline=True,
                        include_aligned=True,
                        nc_threshold=float(nc_thr),
                        ber_threshold_pct=float(ber_thr),
                    )
                st.session_state["atk_all_results"] = all_res
                st.session_state["atk_all_name"] = atk_bundle["name"]
            except Exception as _err:
                st.error(f"Full attack suite failed: {_err}")

        # --- SINGLE ATTACK PREVIEW ---
        if "atk_single_results" in st.session_state:
            s_results = st.session_state["atk_single_results"]
            st.markdown("#### Single Attack Preview & Verification")
            for item in s_results:
                mode_badge = (
                    f" — {item['alignment_mode'].upper()}"
                    if item["attack_type"] in GEOMETRIC_ATTACKS
                    else ""
                )
                st.markdown(
                    f"**{item['attack_type']} ({item['parameter_label']}){mode_badge}**"
                )
                if item["verification_status"] == "VERIFIED":
                    st.success(
                        f"Verification Status: VERIFIED "
                        f"(NC={item['nc']:.4f} ≥ {item['nc_threshold']:.2f}, "
                        f"BER={item['ber_percent']:.2f}% ≤ {item['ber_threshold_pct']:.1f}%)"
                    )
                elif item["verification_status"] == "FAILED":
                    st.warning(
                        f"Verification Status: FAILED "
                        f"(NC={item['nc']:.4f}, BER={item['ber_percent']:.2f}%)"
                    )
                else:
                    st.error(
                        f"Verification Status: EXTRACTION_FAILED ({item['error_message']})"
                    )

                p1, p2, p3, p4, p5 = st.columns(5)
                p1.image(
                    atk_bundle["original"],
                    caption="Original MRI",
                    use_container_width=True,
                )
                p2.image(
                    atk_bundle["watermarked"],
                    caption="Watermarked MRI",
                    use_container_width=True,
                )
                p3.image(
                    item["attacked_image"],
                    caption=f"Attacked MRI ({item['parameter_label']})",
                    use_container_width=True,
                )
                p4.image(
                    atk_bundle["watermark"] * 255,
                    caption="Original Watermark",
                    use_container_width=True,
                )
                if item["extracted_watermark"] is not None:
                    p5.image(
                        item["extracted_watermark"] * 255,
                        caption="Extracted Watermark",
                        use_container_width=True,
                    )
                else:
                    p5.warning("Extraction failed")

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric(
                    "SSIM (orig vs atk)",
                    f"{item['ssim_orig_vs_attacked']:.5f}",
                    delta=f"{item['ssim_orig_vs_attacked'] - atk_bundle['baseline_metrics']['SSIM']:+.5f}",
                )
                psnr_val = item["psnr_orig_vs_attacked_db"]
                m2.metric(
                    "PSNR (orig vs atk)",
                    "∞" if np.isinf(psnr_val) else f"{psnr_val:.2f} dB",
                )
                m3.metric(
                    "BER",
                    "N/A" if np.isnan(item["ber_percent"]) else f"{item['ber_percent']:.2f}%",
                )
                m4.metric(
                    "NC",
                    "N/A" if np.isnan(item["nc"]) else f"{item['nc']:.5f}",
                )
                m5.metric(
                    "Bit Accuracy",
                    "N/A" if np.isnan(item["bit_accuracy_percent"]) else f"{item['bit_accuracy_percent']:.2f}%",
                )

                comp_df = {
                    "Metric": [
                        "SSIM (Original vs Watermarked / Attacked)",
                        "PSNR (dB)",
                        "BER (%)",
                        "NC",
                        "Bit Accuracy (%)",
                        "Verification Status",
                    ],
                    "Before Attack (Baseline)": [
                        f"{atk_bundle['baseline_metrics']['SSIM']:.5f}",
                        f"{atk_bundle['baseline_metrics']['PSNR']:.2f}",
                        f"{atk_bundle['baseline_metrics']['BER']:.2f}",
                        f"{atk_bundle['baseline_metrics']['NC']:.5f}",
                        f"{atk_bundle['baseline_metrics']['Bit Accuracy']:.2f}",
                        "VERIFIED" if atk_bundle["baseline_metrics"]["NC"] >= float(nc_thr) else "FAILED",
                    ],
                    "After Attack": [
                        f"{item['ssim_orig_vs_attacked']:.5f}",
                        "∞" if np.isinf(psnr_val) else f"{psnr_val:.2f}",
                        "N/A" if np.isnan(item["ber_percent"]) else f"{item['ber_percent']:.2f}",
                        "N/A" if np.isnan(item["nc"]) else f"{item['nc']:.5f}",
                        "N/A" if np.isnan(item["bit_accuracy_percent"]) else f"{item['bit_accuracy_percent']:.2f}",
                        item["verification_status"],
                    ],
                }
                st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # --- ALL ATTACKS SUMMARY ---
        if "atk_all_results" in st.session_state:
            all_res = st.session_state["atk_all_results"]
            all_df = results_to_dataframe(all_res, drop_arrays=True)
            st.markdown(
                f"#### Complete Attack Comparison — {st.session_state.get('atk_all_name', atk_bundle['name'])}"
            )
            display_cols = [
                "attack_type",
                "parameter_label",
                "alignment_mode",
                "ssim_orig_vs_attacked",
                "psnr_orig_vs_attacked_db",
                "ber_percent",
                "nc",
                "bit_accuracy_percent",
                "verification_status",
            ]
            st.dataframe(
                all_df[display_cols].rename(columns={
                    "attack_type": "Attack",
                    "parameter_label": "Severity",
                    "alignment_mode": "Alignment",
                    "ssim_orig_vs_attacked": "SSIM",
                    "psnr_orig_vs_attacked_db": "PSNR (dB)",
                    "ber_percent": "BER (%)",
                    "nc": "NC",
                    "bit_accuracy_percent": "Bit Acc (%)",
                    "verification_status": "Status",
                }),
                use_container_width=True,
                hide_index=True,
            )

            # Summary bar charts using Streamlit theme-native rendering
            chart_df = all_df[all_df["attack_type"] != "No Attack (Baseline)"].copy()
            chart_df["Label"] = (
                chart_df["attack_type"]
                + " | "
                + chart_df["parameter_label"].astype(str)
                + " ("
                + chart_df["alignment_mode"].astype(str)
                + ")"
            )
            c_left, c_mid, c_right = st.columns(3)
            with c_left:
                st.markdown("**SSIM (Original vs Attacked)**")
                st.bar_chart(chart_df.set_index("Label")["ssim_orig_vs_attacked"])
            with c_mid:
                st.markdown("**BER (%)**")
                st.bar_chart(chart_df.set_index("Label")["ber_percent"])
            with c_right:
                st.markdown("**Normalized Correlation (NC)**")
                st.bar_chart(chart_df.set_index("Label")["nc"])

            csv_bytes = all_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Single-Image Attack Report CSV",
                data=csv_bytes,
                file_name=f"{st.session_state.get('atk_all_name', 'mri')}_attack_results.csv",
                mime="text/csv",
                key="atk_single_csv_dl",
            )

    # --- SAVED DATASET-LEVEL BENCHMARK ---
    eval_summary_path = OUTPUT_DIR / "attack_evaluation" / "attack_results_summary.csv"
    if eval_summary_path.exists():
        import pandas as _pd
        with st.expander("📊 Full Dataset-Level Robustness Benchmark (Held-Out Testing Set)", expanded=False):
            bench_df = _pd.read_csv(eval_summary_path)
            show_cols = [
                "attack_type",
                "parameter_label",
                "alignment_mode",
                "total_dataset_images",
                "evaluated_images",
                "successful_extractions",
                "failed_extractions",
                "verification_passed_count",
                "verification_success_rate_among_embedded_pct",
                "verification_success_rate_overall_pct",
                "mean_ssim",
                "mean_ber_percent",
                "mean_nc",
            ]
            st.dataframe(bench_df[show_cols], use_container_width=True, hide_index=True)

            chart_dir = OUTPUT_DIR / "attack_evaluation" / "charts"
            for cname, caption in [
                ("ssim_by_attack.png", "Dataset-Level SSIM Across Attacks"),
                ("ber_by_attack.png", "Dataset-Level BER (%) Across Attacks"),
                ("nc_by_attack.png", "Dataset-Level NC Across Attacks"),
                ("verification_success_rate.png", "Verification Success Rates"),
                ("rotation_cropping_alignment_comparison.png", "Direct vs. Aligned Comparison"),
                ("attack_visual_examples.png", "Visual Attack & Extracted Watermark Examples"),
            ]:
                cpath = chart_dir / cname
                if cpath.exists():
                    st.image(str(cpath), caption=caption, use_container_width=True)

            st.download_button(
                "Download Dataset-Level Summary CSV",
                data=eval_summary_path.read_bytes(),
                file_name="attack_results_summary.csv",
                mime="text/csv",
                key="atk_bench_csv_dl",
            )


# =========================================================
# 18. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer-text">
        Explainable Medical Image Watermarking<br>
        CNN • Grad-CAM • Brain Mask • ROI • DWT-DCT<br>
        Academic Research Project
    </div>
    """,
    unsafe_allow_html=True
)

