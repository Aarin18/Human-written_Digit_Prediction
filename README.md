# ✍️ Human-Written Digit Prediction

A machine learning web application that recognizes handwritten digits (0–9) from drawings or uploaded images. Built with **Python, Scikit-learn, MNIST, and Streamlit**, the application allows users to draw a digit directly on a canvas or upload an image and receive an instant prediction with confidence scores.

The project combines an **MLP neural network**, image preprocessing, and data augmentation to make predictions on inputs beyond the original MNIST-style images.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Demo Workflow](#-demo-workflow)
- [Tech Stack](#-tech-stack)
- [How It Works](#-how-it-works)
- [Machine Learning Model](#-machine-learning-model)
- [Image Preprocessing](#-image-preprocessing)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Usage](#-usage)
- [Model Training](#-model-training)
- [Evaluation](#-evaluation)
- [Dependencies](#-dependencies)
- [Limitations](#-limitations)
- [Possible Improvements](#-possible-improvements)
- [Author](#-author)

---

## 🔍 Overview

Handwritten digit recognition is a classic computer vision and machine learning problem. Although people can recognize handwritten numbers easily, computers need to learn visual patterns from examples.

This project uses the **MNIST handwritten digit dataset** to train a Multi-Layer Perceptron (MLP) classifier. A Streamlit interface provides two ways to submit an input:

1. Draw a digit using the on-screen drawing canvas.
2. Upload an image containing a handwritten digit.

The input image is processed and converted into a normalized **28 × 28 grayscale representation** before being passed to the trained model.

The application can predict digits in two modes:

- **1–9:** the default restricted prediction mode.
- **0–9:** the full MNIST digit range.

---

## ✨ Features

### Input options
- Draw digits directly on an interactive HTML5 canvas.
- Undo the most recent drawing stroke.
- Clear the canvas and start again.
- Adjust the drawing brush size.
- Upload PNG, JPG, JPEG, WEBP, or BMP images.
- Automatically detect common light and dark background styles.
- Manually select the uploaded image's color mode.

### Prediction results
- Display the predicted digit.
- Display the model's confidence score.
- Show a probability bar chart for the allowed digits.
- Preview the exact 28 × 28 image representation passed to the model.
- Switch between 1–9 and full 0–9 prediction modes.

### Machine learning
- Train on the MNIST dataset.
- Use an MLP neural network implemented with Scikit-learn.
- Apply light affine and stroke augmentation to training images.
- Evaluate predictions on the official MNIST test split.
- Save the trained model and evaluation information using Joblib.

---

## 🔄 Demo Workflow

The application follows this general prediction pipeline:

```text
        User Input
            |
      +-----+------+
      |            |
   Draw Digit   Upload Image
      |            |
      +-----+------+
            |
      Image Processing
            |
   Grayscale Conversion
            |
 Background Detection
            |
   Noise Reduction
            |
  Digit Detection & Crop
            |
 Aspect Ratio Preserving Resize
            |
   Center on 28 × 28 Canvas
            |
       Normalization
            |
     Trained MLP Model
            |
     Prediction Results
            |
   +--------+---------+
   |        |         |
 Digit   Confidence  Probability
                    Distribution
```

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| NumPy | Numerical operations and image arrays |
| Pandas | Organizing prediction probabilities |
| Pillow (PIL) | Image loading and manipulation |
| SciPy | Image transformations and preprocessing |
| Scikit-learn | MLP model training and evaluation |
| Joblib | Saving and loading the trained model |
| MNIST | Handwritten digit dataset |
| HTML5 Canvas | Interactive digit drawing interface |

---

## 🧠 How It Works

### 1. Dataset: MNIST

The project uses the `mnist_784` dataset through Scikit-learn's `fetch_openml()` function.

MNIST contains grayscale images of handwritten digits from 0 to 9. Each image has a resolution of **28 × 28 pixels**.

The training script uses the official split:

| Dataset | Number of images |
|---|---:|
| Training set | 60,000 |
| Test set | 10,000 |
| Total | 70,000 |

Each image contains 784 pixel values.

### 2. Data normalization

Pixel values are scaled from the original 0–255 range into the 0–1 range:

```python
X = (mnist.data / 255.0).astype(np.float32)
```

Normalization helps keep input values within a consistent range during model training.

### 3. Data augmentation

The training script generates an additional transformed version of every training image.

The augmentation function applies subtle transformations such as:

- Rotation
- Scaling
- Horizontal and vertical translation
- Occasional stroke thickening
- Occasional Gaussian smoothing

This creates a combined training set of 120,000 samples.

The original and augmented images retain their original digit labels.

---

## 🤖 Machine Learning Model

This project uses **MLPClassifier**, a Multi-Layer Perceptron classifier from Scikit-learn.

An MLP is a feed-forward neural network that learns patterns through interconnected layers of neurons.

### Model architecture

```text
       Input Layer
       784 Features
            |
            v
     Hidden Layer 1
        256 Neurons
            |
           ReLU
            |
            v
     Hidden Layer 2
        128 Neurons
            |
           ReLU
            |
            v
      Output Layer
       10 Classes
       (0 to 9)
            |
            v
      Digit Prediction
```

### Model configuration

| Parameter | Configuration |
|---|---|
| Algorithm | MLPClassifier |
| Hidden layers | (256, 128) |
| Activation | ReLU |
| Solver | Adam |
| Batch size | 256 |
| Learning rate | 0.001 |
| Regularization (`alpha`) | 0.0001 |
| Maximum iterations | 35 |
| Early stopping | Enabled |
| Validation fraction | 10% |
| Random state | 42 |

The model produces class probabilities using `predict_proba()`.

The application selects the class with the highest probability as the predicted digit.

### Why MLP?

An MLP can learn complex relationships between image pixels and digit classes. It is a useful starting point for understanding neural networks and classification without requiring a deep learning framework.

---

## 🖼️ Image Preprocessing

Real-world handwriting images may have different sizes, backgrounds, lighting conditions, and stroke thicknesses. The preprocessing pipeline converts these inputs into a representation closer to the MNIST format.

The main preprocessing steps are:

1. **Grayscale conversion:** Converts uploaded or drawn images into grayscale.
2. **Background detection:** Estimates whether the background is light or dark.
3. **Background correction:** Attempts to reduce uneven lighting and shadows.
4. **Foreground extraction:** Separates the digit from its background.
5. **Thresholding:** Uses Otsu-based thresholding to identify the digit.
6. **Noise removal:** Removes small unwanted connected components.
7. **Bounding-box cropping:** Crops the image around the detected digit.
8. **Aspect-ratio preserving resize:** Resizes the digit so its longest dimension is 20 pixels.
9. **Centering:** Places the digit on a 28 × 28 canvas and adjusts its center of mass.
10. **Normalization:** Scales pixel values into the 0–1 range.

The preprocessing function returns a `float32` NumPy array with shape `(28, 28)`, or `None` when no visible digit can be detected.

---

## 📁 Project Structure

```text
Human-written_Digit_Prediction/
│
├── app.py
│   └── Streamlit user interface, drawing canvas,
│       image upload, and prediction display
│
├── preprocess.py
│   └── Image preprocessing and prediction helpers
│
├── train_model.py
│   └── MNIST loading, data augmentation,
│       model training, and evaluation
│
├── models/
│   └── mnist_mlp_model.joblib
│       └── Trained model bundle
│
├── requirements.txt
│   └── Python dependencies
│
├── .gitignore
│
└── README.md
```

---

## 🚀 Getting Started

Follow these steps to run the project locally.

### Prerequisites

- Python installed on your system.
- pip package manager.
- Git (optional, for cloning the repository).
- Internet connection for downloading MNIST when training the model.

### 1. Clone the repository

```bash
git clone https://github.com/Aarin18/Human-written_Digit_Prediction.git
```

```bash
cd Human-written_Digit_Prediction
```

If your repository uses a different URL, replace the URL above with your repository's clone URL.

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

The repository includes a trained model at:

```text
models/mnist_mlp_model.joblib
```

If that model file is present, you can start the application directly:

```bash
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser.

### 5. Train the model again (optional)

If you want to reproduce the training process or generate a new model, run:

```bash
python train_model.py
```

This downloads or loads MNIST, performs augmentation, trains the MLP classifier, evaluates it, and saves the model bundle in the `models/` directory.

After training finishes, start the app:

```bash
streamlit run app.py
```

---

## 🎮 Usage

### Option 1: Draw a digit

1. Start the Streamlit application.
2. Select **Draw** as the input mode.
3. Draw a handwritten digit on the canvas.
4. Adjust the brush size if required.
5. Use Undo or Clear when needed.
6. View the prediction and confidence on the results panel.

### Option 2: Upload an image

1. Select **Upload image**.
2. Upload an image in PNG, JPG, JPEG, WEBP, or BMP format.
3. Choose the appropriate image color mode:
   - Auto-detect
   - Dark digit on light background
   - Light digit on dark background
4. View the predicted digit and probability distribution.

### Change the prediction range

Open the sidebar and select:

- **1–9** to restrict predictions to digits 1 through 9.
- **0–9 (Full MNIST)** to include zero.

The 1–9 mode filters out the zero probability and re-normalizes the remaining class probabilities. It does not use a separately trained 1–9 model.

---

## 🏋️ Model Training

The training script performs the following operations:

1. Loads MNIST using `fetch_openml()`.
2. Normalizes image pixel values.
3. Separates the official 60,000-image training set and 10,000-image test set.
4. Generates augmented training images using affine transformations.
5. Combines original and augmented training samples.
6. Trains an `MLPClassifier`.
7. Evaluates the model on the untouched test set.
8. Calculates full 0–9 and restricted 1–9 accuracy.
9. Generates a classification report and per-digit accuracy.
10. Saves the model and metadata using Joblib.

The saved model bundle includes the classifier, evaluation metrics, class labels, sample counts, epoch count, dataset name, model name, and training timestamp.

---

## 📊 Evaluation

The training script evaluates the model using the official MNIST test set.

It calculates:

- **Accuracy (0–9):** Accuracy across all ten digit classes.
- **Accuracy (1–9):** Accuracy on test samples whose true labels are 1 through 9, with predictions restricted to those classes.
- **Per-class accuracy:** Accuracy calculated separately for each digit.
- **Classification report:** Precision, recall, F1-score, and support for each class.

The Streamlit sidebar displays the accuracy values stored in the trained model bundle.

> The exact accuracy values depend on the saved model. Run `python train_model.py` to generate fresh evaluation results; do not assume a particular score without checking the model output.

---

## 📦 Dependencies

The project dependencies are listed in `requirements.txt`:

```text
streamlit
scikit-learn
joblib
numpy
pillow
scipy
```

Pandas is also used by the Streamlit application to organize prediction probabilities. It is installed as a Streamlit dependency in the normal installation.

---

## ⚠️ Limitations

- The model is trained on MNIST, so unusual handwriting styles may reduce prediction accuracy.
- The model expects one clearly visible digit in the input image.
- Multiple digits, complex backgrounds, heavy shadows, or low-quality images may cause incorrect predictions.
- Confidence is the model's predicted class probability, not a guarantee that the prediction is correct.
- The 1–9 mode filters the trained ten-class model's output; it is not a separate nine-class model.
- Training requires downloading/loading MNIST and can take time depending on the computer.

---

## 🔮 Possible Improvements

Ideas for future development:

- Add a prediction history feature.
- Allow users to test multiple images in one session.
- Add a confusion matrix visualization.
- Compare MLP performance with CNN architectures.
- Add model export and experiment tracking.
- Improve preprocessing for photographs with complex backgrounds.
- Deploy the application so it can be accessed publicly.
- Add a confidence threshold and a clear low-confidence warning.

These are potential future enhancements, not features currently implemented.

---

## 👨‍💻 Author

**Arin Patel**

B.Tech Computer Science & Engineering — Artificial Intelligence & Machine Learning

- GitHub: [@Aarin18](https://github.com/Aarin18)
- LinkedIn: [Arin Patel](https://linkedin.com/in/arin-patel-640468398/)

---

## ⭐ Support

If you find this project useful or interesting, consider giving the repository a ⭐ on GitHub.

Built as a hands-on project to explore **Python, machine learning, neural networks, image preprocessing, and computer vision fundamentals**.
