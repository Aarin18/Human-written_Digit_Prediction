# Handwritten Digit Prediction (MNIST + Streamlit + joblib)

A simple, side-by-side web app for handwritten digit prediction:

- **Left side**: Draw a digit directly on the canvas (with **Undo** / **Clear** and brush size) or **upload an image** (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`).
- **Right side**: Instant predicted digit (**1–9** by default, switchable to **0–9 Full MNIST** in the sidebar), confidence score, probability bar chart, and an expandable **28×28 model input** preview.

Built with **MNIST**, **scikit-learn (`MLPClassifier`)**, **joblib**, and **Streamlit**.

## Project Structure

- `app.py` — Side-by-side Streamlit web app with a built-in HTML5 drawing canvas (no external canvas package needed) and image upload
- `preprocess.py` — MNIST-aligned image preprocessing (auto light/dark background detection, uneven lighting cleanup, noise removal, aspect-preserving resize to 20×20, center-of-mass placement on 28×28)
- `train_model.py` — Downloads MNIST, adds light affine/stroke augmentation for drawn & photographed digits, trains `MLPClassifier (256, 128)`, evaluates on the 10,000-image test set, and saves with `joblib`
- `models/mnist_mlp_model.joblib` — Trained model bundle saved by `train_model.py`
- `requirements.txt` — Python dependencies

## Setup & Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Notes

- **Digit range**: Defaults to **1–9**; open the sidebar to switch to **0–9 (Full MNIST)**.
- **Upload tips**: Auto-detect handles both dark ink on white paper and white ink on dark backgrounds. If a photo has an unusual border, switch **Image color mode** manually.
