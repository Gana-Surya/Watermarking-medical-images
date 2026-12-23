# Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM

## Project Overview

This project presents a medical image watermarking framework that integrates deep learning-based brain tumor classification with a hybrid digital image watermarking technique.

The system is designed to provide medical image authentication, integrity verification, and protection while preserving the diagnostic quality of MRI images.

It combines Convolutional Neural Network (CNN) classification, brain region masking, Region of Interest (ROI) protection, and a hybrid Discrete Wavelet Transform (DWT), Discrete Cosine Transform (DCT), and Quantization Index Modulation (QIM) watermarking approach.

The application provides an interactive interface through which users can upload MRI images, perform classification, embed and extract watermarks, verify image authenticity, and evaluate image quality and watermark robustness.

## Key Features

- **MRI Image Classification:** CNN-based classification of brain MRI images into tumor categories.
- **Brain Region Detection:** Brain masking to identify relevant brain regions.
- **ROI Protection:** Protection of diagnostically important regions during watermark embedding.
- **Hybrid Watermark Embedding:** Integration of DWT, DCT, and QIM techniques.
- **Watermark Extraction:** Recovery of embedded watermark information.
- **Image Authentication:** Verification of watermark integrity and image authenticity.
- **Image Quality Evaluation:** Evaluation using Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index (SSIM).
- **Watermark Evaluation:** Bit Error Rate (BER) and Normalized Correlation (NC).
- **Robustness Evaluation:** Assessment of watermark recovery under different image-processing attacks, where implemented.
- **Interactive Interface:** Streamlit-based graphical user interface.
- **Result Visualization:** Display of original, watermarked, and extracted images along with evaluation metrics.

## System Architecture

The proposed framework follows these major stages:

1. MRI Image Input
2. Image Preprocessing
3. CNN-Based Brain Tumor Classification
4. Brain Mask Generation
5. ROI Identification and Protection
6. DWT Transformation
7. DCT Transformation
8. QIM-Based Watermark Embedding
9. Inverse Transformations and Watermarked Image Generation
10. Watermark Extraction
11. Image Authentication and Verification
12. Performance Evaluation

## Watermarking Methodology

The proposed watermarking framework combines three techniques:

### 1. Discrete Wavelet Transform (DWT)

DWT decomposes the input MRI image into different frequency subbands. This allows watermark information to be embedded in selected transform coefficients.

### 2. Discrete Cosine Transform (DCT)

DCT is applied to selected image regions or blocks to represent image information in the frequency domain.

### 3. Quantization Index Modulation (QIM)

QIM is used to embed watermark bits by quantizing selected transform coefficients according to the watermark information.

The combination of DWT, DCT, and QIM aims to achieve a balance between imperceptibility and robustness.

## Dataset

The project uses the Brain Tumor MRI Dataset available on Kaggle:

**Dataset:** Brain Tumor MRI Dataset

**Source:** https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

The dataset contains MRI images belonging to four categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

The dataset is used for brain MRI classification and related experimental evaluation.

Please refer to the original dataset source for its licensing and usage conditions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| PyTorch | CNN model implementation |
| OpenCV | Image processing |
| NumPy | Numerical computations |
| PyWavelets | DWT implementation |
| SciPy | DCT and inverse DCT |
| Scikit-image | Image quality evaluation |
| Pillow | Image handling |
| Matplotlib | Visualization |

## Performance Evaluation Metrics

The system uses the following metrics to evaluate watermarking performance.

### 1. Peak Signal-to-Noise Ratio (PSNR)

Measures the reconstruction quality of the watermarked image compared with the original image.

### 2. Structural Similarity Index (SSIM)

Measures structural similarity between the original and watermarked images.

### 3. Bit Error Rate (BER)

Measures the proportion of incorrectly recovered watermark bits.

### 4. Normalized Correlation (NC)

Measures the similarity between the original and extracted watermarks.

These metrics are used to assess image quality, watermark recovery accuracy, and watermarking performance.

Actual experimental results should be reported separately after verification.

## Project Structure

```text
Watermarking-medical-images/
│
├── app.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── classification/
│   ├── preprocessing/
│   ├── watermarking/
│   └── evaluation/
│
├── models/
│
├── data/
│
├── outputs/
│
├── screenshots/
│
└── docs/
```

*Note: This is an illustrative structure. Refer to the actual repository for the implemented directory organization.*

## Installation and Setup

### Prerequisites

- Python 3.10 or a compatible version
- Git
- pip
- VS Code or another Python IDE

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sucharitha255/Watermarking-medical-images.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Watermarking-medical-images
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## Application Workflow

1. Launch the Streamlit application.
2. Upload a brain MRI image.
3. Execute the CNN classification process.
4. Generate the brain mask and identify protected regions.
5. Provide or generate the watermark according to the implementation.
6. Perform watermark embedding.
7. Extract the watermark from the watermarked image.
8. Perform verification.
9. Analyze the image quality and watermark evaluation metrics.

## Research Objectives

The primary objectives of this project are:

- To integrate deep learning-based brain tumor classification with medical image watermarking.
- To investigate hybrid DWT-DCT-QIM watermark embedding.
- To preserve important diagnostic brain regions through ROI protection.
- To evaluate the imperceptibility of watermarked MRI images.
- To assess watermark extraction accuracy and robustness.
- To support medical image authentication and integrity verification.

## Future Enhancements

- Evaluation against additional image-processing and geometric attacks.
- Improved watermark robustness and extraction accuracy.
- Integration of patient metadata authentication.
- Extended testing across different medical imaging modalities.
- Comprehensive evaluation across the complete test dataset.
- Deployment in a secure medical image-sharing environment.

## Contributors

**Author:** Datthi Sucharitha

**Institution:** Anil Neerukonda Institute of Technology and Sciences

**Department:** Computer Science and Engineering (Artificial Intelligence and Machine Learning)

**Location:** Visakhapatnam, Andhra Pradesh, India

**Project Contributors / Guides:**
- Sateesh
- Karthikeya
- Gana Surya

## Disclaimer

This project is developed for academic and research purposes. The classification and watermarking outputs are intended for experimental evaluation and should not be considered a substitute for professional medical diagnosis.

## Repository

GitHub: https://github.com/Sucharitha255/Watermarking-medical-images

---

**If you use or build upon this project, please refer to the original dataset and relevant research publications.**
