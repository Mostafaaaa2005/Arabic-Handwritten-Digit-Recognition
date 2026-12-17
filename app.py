from pathlib import Path
import pickle
from typing import TypedDict

import cv2
import numpy as np
import streamlit as st
import torch
from torch import nn


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_DIR / "CNN" / "phase2_best_weights.pt"
SUPPORTED_TYPES = ("png", "jpg", "jpeg")
BoundingBox = tuple[int, int, int, int]


class RecognitionRow(TypedDict):
    boxes: list[BoundingBox]
    crops: list[np.ndarray]
    digits: list[np.ndarray]
    predictions: list[int]
    confidences: list[float]
    number: str


class PipelineResult(TypedDict):
    binary: np.ndarray
    boxes: list[BoundingBox]
    boxed_image: np.ndarray
    crops: list[np.ndarray]
    digits: list[np.ndarray]
    predictions: list[int]
    confidences: list[float]
    rows: list[RecognitionRow]
    number: str


class CustomCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(128, 10),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images)
        return self.classifier(features)


@st.cache_resource(show_spinner="Loading the trained model...")
def load_model() -> CustomCNN:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")

    try:
        state_dict = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise RuntimeError(f"Could not safely load the model checkpoint: {exc}") from exc

    model = CustomCNN()
    try:
        model.load_state_dict(state_dict)
    except (RuntimeError, TypeError) as exc:
        raise RuntimeError(
            "The checkpoint does not match the expected CustomCNN architecture."
        ) from exc

    model.eval()
    return model


def decode_uploaded_image(image_bytes: bytes, file_name: str) -> np.ndarray:
    extension = Path(file_name).suffix.lower().lstrip(".")
    if extension not in SUPPORTED_TYPES:
        raise ValueError("Unsupported image format. Please upload a PNG or JPEG image.")

    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE,
    )
    if image is None:
        raise ValueError("This image could not be read. Try a valid PNG or JPEG file.")
    if image.size == 0:
        raise ValueError("The uploaded image is empty.")
    if image.min() == image.max():
        raise ValueError("The uploaded image is blank.")
    return image


def preprocess_image(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("The input image is empty.")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    _, binary = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    border = np.concatenate((binary[0], binary[-1], binary[:, 0], binary[:, -1]))
    if np.median(border) > 127:
        binary = cv2.bitwise_not(binary)
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)


def find_digit_boxes(binary: np.ndarray) -> list[BoundingBox]:
    contours, _ = cv2.findContours(
        binary.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    min_area = max(6, int(binary.size * 0.00002))
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width * height >= min_area:
            boxes.append((x, y, width, height))
    if not boxes:
        raise ValueError("No digits were detected. Check the image and its contrast.")
    return boxes


def group_boxes_into_rows(boxes: list[BoundingBox]) -> list[list[BoundingBox]]:
    if not boxes:
        return []

    median_height = float(np.median([box[3] for box in boxes]))
    center_tolerance = max(1.0, median_height * 0.5)
    sorted_boxes = sorted(boxes, key=lambda box: (box[1] + box[3] / 2, box[0]))
    rows: list[list[BoundingBox]] = []

    for box in sorted_boxes:
        _, y, _, height = box
        center = y + height / 2
        matching_rows = []
        for index, row in enumerate(rows):
            row_centers = [row_box[1] + row_box[3] / 2 for row_box in row]
            row_heights = [row_box[3] for row_box in row]
            row_tops = [row_box[1] for row_box in row]
            row_bottoms = [row_box[1] + row_box[3] for row_box in row]
            row_center = float(np.median(row_centers))
            row_height = float(np.median(row_heights))
            row_top = float(np.median(row_tops))
            row_bottom = float(np.median(row_bottoms))
            center_distance = abs(center - row_center)
            overlap = max(
                0,
                min(y + height, row_bottom) - max(y, row_top),
            )
            overlap_ratio = overlap / min(height, row_height)
            if center_distance <= center_tolerance or overlap_ratio >= 0.5:
                matching_rows.append((center_distance, index))

        if matching_rows:
            _, row_index = min(matching_rows)
            rows[row_index].append(box)
        else:
            rows.append([box])

    rows.sort(
        key=lambda row: float(
            np.median([box[1] + box[3] / 2 for box in row])
        )
    )
    return [
        sorted(row, key=lambda box: box[0])
        for row in rows
    ]


def extract_crops(
    binary: np.ndarray,
    boxes: list[BoundingBox],
    padding: int = 4,
) -> list[np.ndarray]:
    height, width = binary.shape
    crops = []
    for x, y, box_width, box_height in boxes:
        x0, y0 = max(0, x - padding), max(0, y - padding)
        x1 = min(width, x + box_width + padding)
        y1 = min(height, y + box_height + padding)
        crops.append(binary[y0:y1, x0:x1].copy())
    return crops


def normalize_digit(crop: np.ndarray) -> np.ndarray:
    if crop is None or crop.size == 0:
        raise ValueError("A detected digit crop is empty.")
    height, width = crop.shape
    side = max(height, width)
    square = np.zeros((side, side), dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    square[top : top + height, left : left + width] = crop
    resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0)[None, :, :]


def draw_boxes(
    image: np.ndarray,
    boxes: list[BoundingBox],
) -> np.ndarray:
    result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for number, (x, y, width, height) in enumerate(boxes, 1):
        cv2.rectangle(result, (x, y), (x + width, y + height), (0, 180, 0), 2)
        cv2.putText(
            result,
            str(number),
            (x, max(y, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    return result


def run_pipeline(
    image: np.ndarray,
    model: CustomCNN,
    right_to_left: bool = False,
) -> PipelineResult:
    binary = preprocess_image(image)
    rows_of_boxes = group_boxes_into_rows(find_digit_boxes(binary))
    if right_to_left:
        rows_of_boxes = [list(reversed(row)) for row in rows_of_boxes]
    boxes = [box for row in rows_of_boxes for box in row]
    crops = extract_crops(binary, boxes)
    digits = [normalize_digit(crop) for crop in crops]
    batch = torch.from_numpy(np.stack(digits)).to(dtype=torch.float32)
    if batch.shape[1:] != (1, 28, 28):
        raise ValueError("Digit normalization did not produce 28 × 28 images.")

    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1)
        confidences, predictions = probabilities.max(dim=1)

    prediction_list = [int(value) for value in predictions.tolist()]
    confidence_list = [float(value) for value in confidences.tolist()]
    rows = []
    offset = 0
    for row_boxes in rows_of_boxes:
        end = offset + len(row_boxes)
        row_predictions = prediction_list[offset:end]
        rows.append(
            {
                "boxes": row_boxes,
                "crops": crops[offset:end],
                "digits": digits[offset:end],
                "predictions": row_predictions,
                "confidences": confidence_list[offset:end],
                "number": "".join(str(value) for value in row_predictions),
            }
        )
        offset = end

    return {
        "binary": binary,
        "boxes": boxes,
        "boxed_image": draw_boxes(image, boxes),
        "crops": crops,
        "digits": digits,
        "predictions": prediction_list,
        "confidences": confidence_list,
        "rows": rows,
        "number": "\n".join(row["number"] for row in rows),
    }


def main() -> None:
    st.set_page_config(
        page_title="Arabic Handwritten Digit Recognition",
        page_icon="🔢",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
        }
        .stApp,
        [data-testid="stAppViewContainer"] {
            background: #f3f6fa;
            color: #26384a;
            color-scheme: light;
        }
        .block-container {
            max-width: 1120px;
            padding: 1.4rem 1.5rem 2.5rem;
        }
        [data-testid="stVerticalBlock"] { gap: .85rem; }
        .hero {
            background: linear-gradient(120deg, #17364b, #28627b);
            color: #fff;
            padding: 1.4rem 1.7rem;
            border-radius: 16px;
            margin-bottom: .35rem;
        }
        .hero h1 { margin: 0; font-size: 1.9rem; }
        .hero p {
            margin: .45rem 0 0;
            color: #dceaf0 !important;
        }
        [data-testid="stWidgetLabel"] p,
        [data-testid="stMarkdownContainer"] p,
        .stCheckbox label {
            color: #34495c;
        }
        [data-testid="stCheckbox"] label > div:first-of-type {
            background: #fff !important;
            border: 1px solid #9aafbf !important;
            border-radius: 5px !important;
            box-shadow: none !important;
        }
        [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type {
            background: #28627b !important;
            border-color: #28627b !important;
        }
        [data-testid="stAlert"] {
            background: #fff !important;
            border: 1px solid #dfe7ee !important;
            border-radius: 10px !important;
        }
        [data-testid="stAlert"] * { color: #52697d !important; }
        [data-testid="stFileUploaderDropzone"] {
            background: #fff !important;
            border: 1px dashed #9aafbf !important;
            border-radius: 12px !important;
            padding: .8rem 1rem !important;
        }
        [data-testid="stFileUploaderDropzone"] * {
            color: #40596e !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background: #eaf2f7 !important;
            border: 1px solid #d4e0e9 !important;
            border-radius: 8px !important;
            color: #234c66 !important;
        }
        [data-testid="stFileUploaderDropzone"] button:hover {
            background: #dceaf2 !important;
            border-color: #b8ccd9 !important;
        }
        [data-testid="stFileChip"] {
            background: #edf3f7 !important;
            border: 1px solid #d8e2e9 !important;
            border-radius: 9px !important;
            color: #34495c !important;
        }
        [data-testid="stFileChip"] * {
            color: #34495c !important;
        }
        [data-testid="stFileChipDeleteBtn"] button {
            color: #60798b !important;
        }
        [data-testid="stBaseButton-borderlessIcon"] {
            background: #eaf2f7 !important;
            border-radius: 8px !important;
            color: #315a73 !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #fff;
            border-color: #dfe7ee !important;
            border-radius: 12px !important;
        }
        [data-testid="stImage"] img {
            border-radius: 8px;
        }
        .result-card {
            background: #fff;
            border: 1px solid #dfe7ee;
            border-radius: 12px;
            padding: 1rem 1.25rem;
        }
        .result-label { color: #617589; font-size: .9rem; }
        .result-number {
            color: #1d4a63;
            font-size: 2.25rem;
            font-weight: 700;
            white-space: pre-line;
            line-height: 1.35;
        }
        @media (max-width: 700px) {
            .block-container { padding: 1rem .85rem 2rem; }
            .hero { padding: 1.1rem 1.2rem; }
            .hero h1 { font-size: 1.45rem; }
            .result-number { font-size: 1.8rem; }
        }
        </style>
        <div class="hero">
          <h1>Arabic Handwritten Digit Recognition</h1>
          <p>Upload an image to segment handwritten digits and recognize them with the trained CNN.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        model = load_model()
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        st.error(f"Model loading failed: {exc}")
        st.stop()

    with st.container(border=True):
        st.markdown("#### Upload an image")
        uploaded_file = st.file_uploader(
            "Choose a handwritten digit image",
            type=SUPPORTED_TYPES,
            help="Supported formats: PNG, JPG, JPEG.",
            label_visibility="collapsed",
        )
        reverse_order = st.checkbox(
            "Reverse digit order (right-to-left)",
            value=False,
        )

    if uploaded_file is None:
        st.info("Upload an image to see the processed image, digit segments, and prediction.")
        return

    image_bytes = uploaded_file.getvalue()
    try:
        image = decode_uploaded_image(image_bytes, uploaded_file.name)
        result = run_pipeline(image, model, right_to_left=reverse_order)
    except (ValueError, cv2.error) as exc:
        st.error(str(exc))
        return

    st.subheader("Image processing")
    original_column, processed_column, detected_column = st.columns(
        3,
        gap="medium",
    )
    with original_column:
        with st.container(border=True):
            st.markdown("**Original image**")
            st.image(image_bytes, use_container_width=True)
    with processed_column:
        with st.container(border=True):
            st.markdown("**Processed image**")
            st.image(result["binary"], clamp=True, use_container_width=True)
    with detected_column:
        with st.container(border=True):
            st.markdown("**Detected digits**")
            st.image(result["boxed_image"], channels="BGR", use_container_width=True)

    st.markdown(
        f"""
        <div class="result-card">
          <div class="result-label">Recognized number</div>
          <div class="result-number">{result["number"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    segment_count = len(result["predictions"])
    st.subheader(f"Digit segments ({segment_count})")
    for row_number, row in enumerate(result["rows"], start=1):
        with st.container(border=True):
            st.markdown(f"**Row {row_number} · {row['number']}**")
            for start in range(0, len(row["predictions"]), 5):
                end = min(start + 5, len(row["predictions"]))
                for column, index in zip(st.columns(end - start), range(start, end)):
                    with column:
                        st.image(row["digits"][index][0], clamp=True, use_container_width=True)
                        st.markdown(f"**Segment {index + 1}: {row['predictions'][index]}**")
                        st.caption(f"Confidence: {row['confidences'][index]:.1%}")

    st.caption(
        "Confidence is the model's maximum softmax probability and is not a calibrated guarantee."
    )


if __name__ == "__main__":
    main()
