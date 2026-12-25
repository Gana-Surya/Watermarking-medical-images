# Contributing Guide

Thank you for your interest in **Watermarking Medical Images Using Deep Learning and Hybrid DWT-DCT-QIM**.

## Contribution Workflow

1. Fork the repository and create a descriptive feature branch (`git checkout -b feature/my-improvement`).
2. Follow the existing project structure (`src/` for core algorithms, `app.py` for the Streamlit UI, `outputs/` for generated artifacts).
3. Do **not** commit:
   - The full Kaggle dataset (`data/` is ignored in `.gitignore`).
   - Virtual environments (`.venv/`), caches (`__pycache__/`, `*.pyc`), or credentials (`.env`).
   - Unverified or fabricated experimental metrics.
4. Preserve existing baseline results (`outputs/attack_evaluation/`). Store new experiments under a separate directory so comparisons remain reproducible.
5. Run the unit tests before opening a pull request:
   ```powershell
   py -3 -m py_compile app.py
   py -3 test_attack_simulation.py
   ```
6. Open a pull request describing the change, motivation, and exact test commands executed.

## Scientific Integrity Policy

- Never hide embedding failures or report attack verification rates using misleading denominators.
- Clearly distinguish implemented behavior from proposed future improvements.
- Document any change to random seeds, quantization step `Δ`, ROI thresholds, or model weights.
