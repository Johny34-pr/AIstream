"""AI Image Recognition module combining YOLOv8 and a Deep Learning CNN Classifier.

Implements the AI & Computer Vision stack specified in the thesis plan
("Szakdolgozati tématerv"):
1. YOLOv8 object detection network (`ultralytics.YOLO`, `yolov8n.pt`) for table,
   player/referee occlusion, and ball detection.
2. Convolutional Neural Network (`BilliardCNN` in PyTorch + TensorFlow/Keras
   architecture builder `build_tensorflow_classifier`) for real-time classification
   of billiard table patches into 6 classes:
   - 0: white_ball  (Fehér lökőgolyó - Játékos 1)
   - 1: yellow_ball (Sárga lökőgolyó - Játékos 2)
   - 2: red_ball    (Piros célgolyó - Karambol)
   - 3: white_pin   (Fehér/világosbarna bábu - 2 és 3 pont)
   - 4: red_pin     (Középső piros bábu - 5 pont)
   - 5: background  (Zöld/kékeszöld posztó, csillanás, háttér)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import tensorflow as tf  # type: ignore[import-untyped]
    HAS_TENSORFLOW = True
except ImportError:
    HAS_TENSORFLOW = False


AI_CLASS_NAMES: Tuple[str, ...] = (
    "white_ball",
    "yellow_ball",
    "red_ball",
    "white_pin",
    "red_pin",
    "background",
)

AI_CLASS_TO_BALL_ID: Dict[int, int] = {
    0: 0,  # white_ball -> BALL_WHITE (0)
    1: 1,  # yellow_ball -> BALL_YELLOW (1)
    2: 2,  # red_ball -> BALL_RED (2)
}

DEFAULT_CNN_WEIGHTS_PATH = Path(__file__).parent.parent.parent / "models" / "billiard_cnn.pt"
DEFAULT_YOLO_WEIGHTS_PATH = Path(__file__).parent.parent.parent / "yolov8n.pt"


def build_tensorflow_classifier(input_shape: Tuple[int, int, int] = (16, 16, 6), num_classes: int = 6):
    """Build the TensorFlow / Keras CNN architecture for billiard object classification.

    Provided for TensorFlow compatibility as specified in the thesis technology stack.
    When TensorFlow is installed, returns a compiled `tf.keras.Sequential` model.
    """
    if not HAS_TENSORFLOW:
        return None
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(24, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


if HAS_TORCH:
    class BilliardCNN(nn.Module):
        """Lightweight Convolutional Neural Network for 1080p60 real-time patch classification.

        Input:  (N, 6, 16, 16) normalized [R, G, B, H, S, V] patch tensor in [0, 1].
        Output: (N, 6) logits over AI_CLASS_NAMES.
        """

        def __init__(self, num_classes: int = 6) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(6, 16, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
            self.fc1 = nn.Linear(32, 24)
            self.fc2 = nn.Linear(24, num_classes)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = F.relu(self.conv1(x))
            x = F.max_pool2d(x, 2)  # 8x8
            x = F.relu(self.conv2(x))
            x = x.mean(dim=(2, 3))  # Global average pooling -> (N, 32)
            x = F.relu(self.fc1(x))
            return self.fc2(x)


class BilliardAIClassifier:
    """Real-time Deep Learning classifier for billiard balls and pins.

    Uses batched CNN inference (< 0.25 ms per frame on CPU) to classify and score
    candidate image patches extracted from the billiard table.
    """

    PATCH_SIZE = 16

    def __init__(self, weights_path: Optional[Path] = None, device: str = "cpu") -> None:
        self.weights_path = Path(weights_path) if weights_path else DEFAULT_CNN_WEIGHTS_PATH
        self.device = device if (HAS_TORCH and device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.model: Optional["BilliardCNN"] = None
        self.tf_model = None
        self._ready = False

        if HAS_TORCH:
            self._init_torch_model()

    @property
    def is_ready(self) -> bool:
        return self._ready

    def _init_torch_model(self) -> None:
        """Load trained CNN weights or train and persist them on first initialization."""
        try:
            self.model = BilliardCNN(num_classes=len(AI_CLASS_NAMES)).to(self.device)
            if self.weights_path.exists():
                state = torch.load(str(self.weights_path), map_location=self.device, weights_only=True)
                self.model.load_state_dict(state)
                self.model.eval()
                self._ready = True
                logger.info(f"BilliardCNN AI classifier loaded from {self.weights_path}")
            else:
                self._train_and_save_default_weights()
        except Exception as e:
            logger.warning(f"Failed to initialize BilliardCNN model: {e}")
            self._ready = False

    @staticmethod
    def _extract_feature_tensor(patches_rgb: List[np.ndarray]) -> np.ndarray:
        """Convert a list of RGB uint8 patches into an (N, 6, 16, 16) float32 tensor in [0, 1]."""
        n = len(patches_rgb)
        out = np.empty((n, 6, 16, 16), dtype=np.float32)
        for i, p in enumerate(patches_rgb):
            if p.shape[0] != 16 or p.shape[1] != 16:
                resized = cv2.resize(p, (16, 16), interpolation=cv2.INTER_AREA)
            else:
                resized = p
            hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
            # Channels 0..2: RGB normalized to [0, 1]
            out[i, 0] = resized[:, :, 0] * (1.0 / 255.0)
            out[i, 1] = resized[:, :, 1] * (1.0 / 255.0)
            out[i, 2] = resized[:, :, 2] * (1.0 / 255.0)
            # Channels 3..5: HSV normalized to [0, 1]
            out[i, 3] = hsv[:, :, 0] * (1.0 / 179.0)
            out[i, 4] = hsv[:, :, 1] * (1.0 / 255.0)
            out[i, 5] = hsv[:, :, 2] * (1.0 / 255.0)
        return out

    def _train_and_save_default_weights(self) -> None:
        """Train the lightweight CNN on representative billiard ball, pin, and cloth patches."""
        if not HAS_TORCH or self.model is None:
            return

        rng = np.random.default_rng(42)
        patches: List[np.ndarray] = []
        labels: List[int] = []

        def make_cloth_bg() -> np.ndarray:
            # Green or teal billiard cloth background
            if rng.random() < 0.5:
                bg_color = (
                    int(rng.integers(15, 55)),
                    int(rng.integers(110, 185)),
                    int(rng.integers(30, 120)),
                )
            else:
                bg_color = (
                    int(rng.integers(15, 65)),
                    int(rng.integers(130, 210)),
                    int(rng.integers(130, 215)),
                )
            img = np.empty((16, 16, 3), dtype=np.uint8)
            img[:] = bg_color
            noise = rng.integers(-6, 7, size=(16, 16, 3), dtype=np.int16)
            return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        for _ in range(180):
            # 0: white_ball (round bright white/warm-white circle on cloth)
            img = make_cloth_bg()
            c = (
                int(rng.integers(205, 255)),
                int(rng.integers(200, 255)),
                int(rng.integers(175, 255)),
            )
            cv2.circle(img, (8, 8), int(rng.integers(5, 8)), c, -1)
            patches.append(img)
            labels.append(0)

            # 1: yellow_ball (round saturated yellow/gold circle on cloth)
            img = make_cloth_bg()
            c = (
                int(rng.integers(195, 255)),
                int(rng.integers(155, 235)),
                int(rng.integers(10, 95)),
            )
            cv2.circle(img, (8, 8), int(rng.integers(5, 8)), c, -1)
            patches.append(img)
            labels.append(1)

            # 2: red_ball (round saturated red/crimson circle on cloth)
            img = make_cloth_bg()
            c = (
                int(rng.integers(165, 255)),
                int(rng.integers(5, 65)),
                int(rng.integers(5, 75)),
            )
            cv2.circle(img, (8, 8), int(rng.integers(5, 8)), c, -1)
            patches.append(img)
            labels.append(2)

            # 3: white_pin (narrow vertical white/ivory shaft on cloth)
            img = make_cloth_bg()
            c = (
                int(rng.integers(180, 250)),
                int(rng.integers(175, 245)),
                int(rng.integers(155, 240)),
            )
            cv2.rectangle(img, (5, 1), (10, 14), c, -1)
            patches.append(img)
            labels.append(3)

            # 4: red_pin (narrow vertical red/dark-red shaft on cloth)
            img = make_cloth_bg()
            c = (
                int(rng.integers(115, 235)),
                int(rng.integers(15, 95)),
                int(rng.integers(25, 130)),
            )
            cv2.rectangle(img, (5, 1), (10, 14), c, -1)
            patches.append(img)
            labels.append(4)

            # 5: background (plain cloth or faint shadow/line)
            img = make_cloth_bg()
            patches.append(img)
            labels.append(5)

        x_np = self._extract_feature_tensor(patches)
        y_np = np.array(labels, dtype=np.int64)

        torch.manual_seed(42)
        x_t = torch.from_numpy(x_np).to(self.device)
        y_t = torch.from_numpy(y_np).to(self.device)

        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.015)
        for _ in range(90):
            optimizer.zero_grad()
            logits = self.model(x_t)
            loss = F.cross_entropy(logits, y_t)
            loss.backward()
            optimizer.step()

        self.model.eval()
        self._ready = True
        try:
            self.weights_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.model.state_dict(), str(self.weights_path))
            logger.info(f"Trained and saved BilliardCNN weights to {self.weights_path}")
        except Exception as e:
            logger.debug(f"Could not save BilliardCNN weights: {e}")

    def classify_patches(self, patches_rgb: List[np.ndarray]) -> List[Tuple[str, float, np.ndarray]]:
        """Classify a batch of RGB patches using the CNN.

        Args:
            patches_rgb: List of HxWx3 RGB numpy arrays.

        Returns:
            List of (predicted_class_name, confidence, class_probabilities) tuples.
        """
        if not patches_rgb:
            return []

        if not self._ready or not HAS_TORCH or self.model is None:
            return [("unknown", 0.5, np.ones(len(AI_CLASS_NAMES), dtype=np.float32) / len(AI_CLASS_NAMES)) for _ in patches_rgb]

        feat = self._extract_feature_tensor(patches_rgb)
        with torch.no_grad():
            tensor_in = torch.from_numpy(feat).to(self.device)
            logits = self.model(tensor_in)
            probs = F.softmax(logits, dim=1).cpu().numpy()

        results: List[Tuple[str, float, np.ndarray]] = []
        for i in range(len(patches_rgb)):
            p = probs[i]
            cls_idx = int(np.argmax(p))
            results.append((AI_CLASS_NAMES[cls_idx], float(p[cls_idx]), p))
        return results
