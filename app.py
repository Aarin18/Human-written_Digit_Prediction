"""Simple side-by-side Streamlit app for handwritten digit prediction (MNIST + joblib)."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from preprocess import predict_digit, preprocess_digit_image

MODEL_PATH = Path(__file__).parent / "models" / "mnist_mlp_model.joblib"
CANVAS_SIZE = 320

st.set_page_config(
    page_title="Digit Predictor",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Register an inline HTML5 canvas via Streamlit components v2 so it works
# reliably on modern Streamlit + Python 3.14 without external package bugs.
_CANVAS_HTML = """
<div id="digit-pad-root" class="pad-root">
  <canvas id="digit-canvas" class="digit-canvas" width="320" height="320"></canvas>
  <div class="pad-actions">
    <button id="btn-undo" type="button" class="pad-btn" disabled>Undo</button>
    <button id="btn-clear" type="button" class="pad-btn pad-btn-danger" disabled>Clear</button>
  </div>
</div>
"""

_CANVAS_CSS = """
.pad-root {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 10px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.digit-canvas {
  width: 100%;
  max-width: 340px;
  aspect-ratio: 1 / 1;
  background: #000000;
  border: 2px solid rgba(148, 163, 184, 0.35);
  border-radius: 14px;
  cursor: crosshair;
  touch-action: none;
  display: block;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
}
.digit-canvas:hover {
  border-color: rgba(99, 102, 241, 0.7);
}
.pad-actions {
  display: flex;
  gap: 8px;
  width: 100%;
  max-width: 340px;
}
.pad-btn {
  flex: 1;
  padding: 8px 14px;
  border-radius: 9px;
  border: 1px solid rgba(148, 163, 184, 0.35);
  background: rgba(148, 163, 184, 0.10);
  color: inherit;
  font-size: 0.9rem;
  font-weight: 500;
  cursor: pointer;
  transition: background 0.15s ease, border-color 0.15s ease, opacity 0.15s ease;
}
.pad-btn:hover:not(:disabled) {
  background: rgba(148, 163, 184, 0.22);
  border-color: rgba(148, 163, 184, 0.65);
}
.pad-btn-danger:hover:not(:disabled) {
  background: rgba(239, 68, 68, 0.16);
  border-color: rgba(239, 68, 68, 0.65);
}
.pad-btn:disabled {
  opacity: 0.4;
  cursor: not-allowed;
}
"""

_CANVAS_JS = """
const canvasStateMap = new WeakMap();

export default function(component) {
  const { data, setStateValue, parentElement } = component;
  const strokeWidth = Number(data?.strokeWidth ?? 22);
  const canvasSize = Number(data?.canvasSize ?? 320);

  const canvas = parentElement.querySelector("#digit-canvas");
  const undoBtn = parentElement.querySelector("#btn-undo");
  const clearBtn = parentElement.querySelector("#btn-clear");
  if (!canvas || !undoBtn || !clearBtn) return;

  // Keep drawing state alive across Streamlit reruns (e.g., brush size changes).
  let state = canvasStateMap.get(canvas);
  if (state) {
    state.strokeWidth = strokeWidth;
    return;
  }

  canvas.width = canvasSize;
  canvas.height = canvasSize;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  state = {
    strokeWidth,
    drawing: false,
    lastX: 0,
    lastY: 0,
    strokes: [],
    currentStroke: null,
  };
  canvasStateMap.set(canvas, state);

  function fillBlack() {
    ctx.fillStyle = "#000000";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  function drawStroke(stroke) {
    if (!stroke || stroke.points.length === 0) return;
    ctx.strokeStyle = "#FFFFFF";
    ctx.fillStyle = "#FFFFFF";
    ctx.lineWidth = stroke.width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (stroke.points.length === 1) {
      const p = stroke.points[0];
      ctx.beginPath();
      ctx.arc(p.x, p.y, stroke.width / 2, 0, Math.PI * 2);
      ctx.fill();
      return;
    }

    ctx.beginPath();
    ctx.moveTo(stroke.points[0].x, stroke.points[0].y);
    for (let i = 1; i < stroke.points.length; i++) {
      ctx.lineTo(stroke.points[i].x, stroke.points[i].y);
    }
    ctx.stroke();
  }

  function redrawAll() {
    fillBlack();
    for (const s of state.strokes) {
      drawStroke(s);
    }
    const hasStrokes = state.strokes.length > 0;
    undoBtn.disabled = !hasStrokes;
    clearBtn.disabled = !hasStrokes;
  }

  function emitImage() {
    if (state.strokes.length === 0) {
      setStateValue("image", null);
    } else {
      setStateValue("image", canvas.toDataURL("image/png"));
    }
  }

  function getPoint(e) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (e.clientX - rect.left) * scaleX,
      y: (e.clientY - rect.top) * scaleY,
    };
  }

  const onPointerDown = (e) => {
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    const pt = getPoint(e);
    state.drawing = true;
    state.currentStroke = { width: state.strokeWidth, points: [pt] };
    state.strokes.push(state.currentStroke);

    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, state.strokeWidth / 2, 0, Math.PI * 2);
    ctx.fill();

    undoBtn.disabled = false;
    clearBtn.disabled = false;
  };

  const onPointerMove = (e) => {
    if (!state.drawing || !state.currentStroke) return;
    e.preventDefault();
    const pt = getPoint(e);
    const pts = state.currentStroke.points;
    const prev = pts[pts.length - 1];
    pts.push(pt);

    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = state.currentStroke.width;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pt.x, pt.y);
    ctx.stroke();
  };

  const onPointerUp = (e) => {
    if (!state.drawing) return;
    state.drawing = false;
    state.currentStroke = null;
    if (canvas.hasPointerCapture?.(e.pointerId)) {
      canvas.releasePointerCapture(e.pointerId);
    }
    emitImage();
  };

  const onUndo = () => {
    if (state.strokes.length === 0) return;
    state.strokes.pop();
    redrawAll();
    emitImage();
  };

  const onClear = () => {
    if (state.strokes.length === 0) return;
    state.strokes = [];
    redrawAll();
    emitImage();
  };

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointercancel", onPointerUp);
  undoBtn.addEventListener("click", onUndo);
  clearBtn.addEventListener("click", onClear);

  fillBlack();

  return () => {
    canvas.removeEventListener("pointerdown", onPointerDown);
    canvas.removeEventListener("pointermove", onPointerMove);
    canvas.removeEventListener("pointerup", onPointerUp);
    canvas.removeEventListener("pointercancel", onPointerUp);
    undoBtn.removeEventListener("click", onUndo);
    clearBtn.removeEventListener("click", onClear);
    canvasStateMap.delete(canvas);
  };
}
"""

digit_canvas = st.components.v2.component(
    "digit_drawing_pad",
    html=_CANVAS_HTML,
    css=_CANVAS_CSS,
    js=_CANVAS_JS,
    isolate_styles=True,
)


st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 1.5rem;
        max-width: 980px;
    }
    .pred-card {
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 16px;
        padding: 20px 24px;
        text-align: center;
        background: rgba(148, 163, 184, 0.06);
        margin-bottom: 14px;
    }
    .pred-label {
        font-size: 0.78rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        opacity: 0.65;
        margin-bottom: 2px;
    }
    .pred-digit {
        font-size: 5.5rem;
        font-weight: 800;
        line-height: 1.05;
        margin: 0;
    }
    .pred-conf {
        font-size: 0.95rem;
        font-weight: 600;
        margin-top: 6px;
        opacity: 0.85;
    }
    .pred-placeholder {
        font-size: 4.5rem;
        font-weight: 700;
        line-height: 1.1;
        opacity: 0.25;
        margin: 0;
    }
    .pred-hint {
        font-size: 0.9rem;
        opacity: 0.65;
        margin-top: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading MNIST model...")
def load_model_bundle(path_str: str) -> dict:
    return joblib.load(path_str)


def decode_data_url(data_url: str) -> Image.Image:
    _, encoded = data_url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(encoded)))


def render_prediction_panel(
    processed: np.ndarray | None,
    model,
    allowed_digits: list[int],
    empty_message: str,
) -> None:
    if processed is None:
        st.markdown(
            f"""
            <div class="pred-card">
                <div class="pred-label">Prediction</div>
                <p class="pred-placeholder">—</p>
                <div class="pred-hint">{empty_message}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    digit, confidence, probs = predict_digit(
        model, processed, allowed_digits=allowed_digits
    )

    st.markdown(
        f"""
        <div class="pred-card">
            <div class="pred-label">Predicted Digit</div>
            <p class="pred-digit">{digit}</p>
            <div class="pred-conf">{confidence * 100:.1f}% confidence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Compact probability chart across active digits.
    prob_df = pd.DataFrame(
        {
            "Digit": [str(d) for d in sorted(probs.keys())],
            "Probability (%)": [round(probs[d] * 100.0, 2) for d in sorted(probs.keys())],
        }
    ).set_index("Digit")
    st.bar_chart(prob_df, height=190, width="stretch")

    # Show the exact 28x28 input fed into the model in a clean compact row.
    with st.expander("View 28×28 model input"):
        preview_u8 = np.clip(processed * 255.0, 0, 255).astype(np.uint8)
        preview_img = Image.fromarray(preview_u8, mode="L").resize(
            (112, 112), Image.Resampling.NEAREST
        )
        st.image(preview_img, width=112, caption="Centered MNIST input (28×28)")


def main() -> None:
    st.title("Handwritten Digit Predictor")
    st.caption("Draw a digit or upload an image — powered by MNIST, scikit-learn, and joblib.")

    if not MODEL_PATH.exists():
        st.error(
            f"Trained model not found at `{MODEL_PATH}`. "
            "Run `python train_model.py` first to download MNIST and create the joblib model."
        )
        return

    bundle = load_model_bundle(str(MODEL_PATH))
    model = bundle["model"]

    with st.sidebar:
        st.header("Settings")
        digit_range = st.radio(
            "Allowed digit range",
            options=["1–9", "0–9 (Full MNIST)"],
            index=0,
            help="Switch between predicting digits 1–9 only or full MNIST (0–9).",
        )
        allowed_digits = list(range(1, 10)) if digit_range == "1–9" else list(range(0, 10))

        st.divider()
        st.subheader("Model info")
        size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
        st.write(f"**Model:** {bundle.get('model_name', 'MLPClassifier')}")
        st.write(f"**Dataset:** {bundle.get('dataset', 'MNIST')}")
        st.write(f"**Accuracy (1–9):** {bundle.get('accuracy_1_9', 0.0) * 100:.2f}%")
        st.write(f"**Accuracy (0–9):** {bundle.get('accuracy_0_9', 0.0) * 100:.2f}%")
        st.write(f"**Model file:** {size_mb:.2f} MB (`joblib`)")

    # Simple, efficient side-by-side layout: input on the left, prediction on the right.
    left_col, right_col = st.columns([1.05, 1.0], gap="large")

    processed_input: np.ndarray | None = None
    empty_hint = "Draw a digit on the left to predict instantly."

    with left_col:
        input_mode = st.radio(
            "Input mode",
            options=["Draw", "Upload image"],
            horizontal=True,
            label_visibility="collapsed",
        )

        if input_mode == "Draw":
            brush_size = st.slider(
                "Brush size",
                min_value=14,
                max_value=36,
                value=22,
                step=2,
            )
            canvas_result = digit_canvas(
                data={"strokeWidth": brush_size, "canvasSize": CANVAS_SIZE},
                default={"image": None},
                key="main_digit_canvas",
                on_image_change=lambda: None,
            )
            data_url = canvas_result.get("image") if canvas_result is not None else None
            if data_url:
                pil_drawing = decode_data_url(data_url)
                processed_input = preprocess_digit_image(pil_drawing, invert_mode="keep")
            empty_hint = "Draw a digit on the canvas to predict instantly."
        else:
            uploaded = st.file_uploader(
                "Upload a digit image",
                type=["png", "jpg", "jpeg", "webp", "bmp"],
                label_visibility="collapsed",
            )
            invert_choice = st.selectbox(
                "Image color mode",
                options=["Auto-detect", "Dark digit on light background", "Light digit on dark background"],
                index=0,
            )
            invert_map = {
                "Auto-detect": "auto",
                "Dark digit on light background": "invert",
                "Light digit on dark background": "keep",
            }
            if uploaded is not None:
                try:
                    uploaded_img = Image.open(uploaded)
                    st.image(uploaded_img, width=320, caption=uploaded.name)
                    processed_input = preprocess_digit_image(
                        uploaded_img, invert_mode=invert_map[invert_choice]
                    )
                    if processed_input is None:
                        empty_hint = "Could not detect a clear digit. Try switching color mode."
                except Exception as exc:
                    st.error(f"Could not read image: {exc}")
                    processed_input = None
            else:
                empty_hint = "Upload an image containing a digit on the left."

    with right_col:
        render_prediction_panel(
            processed=processed_input,
            model=model,
            allowed_digits=allowed_digits,
            empty_message=empty_hint,
        )


if __name__ == "__main__":
    main()
