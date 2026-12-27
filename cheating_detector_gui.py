"""
Exam Cheating Detector - GUI
============================
Desktop window for the live cheating detector (head pose + eye gaze -> ML model).

Put this file in the SAME folder as:
    shape_predictor_68_face_landmarks (1).dat
    svm_head_gaze.pkl, rf_head_gaze.pkl, mlp_head_gaze.pkl   (models trained from scratch)
    pretrained_models.json   (TabPFN / TabICL / TabDPT answers + comparison results,
                              made by build_pretrained_models.py)

Install once:
    pip install PySide6 opencv-python dlib numpy pandas scikit-learn joblib
    (on Windows, if "pip install dlib" fails, use:  pip install dlib-bin)

Run:
    python cheating_detector_gui.py
"""
import os
import sys
import glob
import json
import time
import warnings
from datetime import datetime
from math import hypot, atan2, cos, sin, degrees, radians

import cv2
import dlib
import joblib
import numpy as np
import pandas as pd

from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QImage, QPixmap, QColor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton, QComboBox, QSpinBox,
    QDoubleSpinBox, QCheckBox, QGroupBox, QGridLayout, QHBoxLayout, QVBoxLayout,
    QProgressBar, QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog,
    QMessageBox, QSizePolicy, QTabWidget,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# =====================================================================
#  PART 1 - DETECTION FUNCTIONS (copied unchanged from cheating_detector_v2.ipynb)
# =====================================================================
#util
def midpoint(p1, p2):
    return (
        int((p1.x + p2.x) / 2),
        int((p1.y + p2.y) / 2),
    )


#blinking
def get_blinking_ratio(eye_points, facial_landmarks):
    left_point  = (facial_landmarks.part(eye_points[0]).x,
                   facial_landmarks.part(eye_points[0]).y)
    right_point = (facial_landmarks.part(eye_points[3]).x,
                   facial_landmarks.part(eye_points[3]).y)
    center_top    = midpoint(facial_landmarks.part(eye_points[1]),
                             facial_landmarks.part(eye_points[2]))
    center_bottom = midpoint(facial_landmarks.part(eye_points[5]),
                             facial_landmarks.part(eye_points[4]))

    hor_line_length = hypot(left_point[0]   - right_point[0],
                            left_point[1]   - right_point[1])
    ver_line_length = hypot(center_top[0]   - center_bottom[0],
                            center_top[1]   - center_bottom[1])

    return hor_line_length / ver_line_length


def get_eye_regions(landmarks):
    """Return (left_eye_region, right_eye_region) as int32 arrays."""
    left_eye_region = np.array([
        (landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)
    ], np.int32)

    right_eye_region = np.array([
        (landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)
    ], np.int32)

    return left_eye_region, right_eye_region


#get eye segment
def segment_eye(gray, eye_landmarks):
    height, width = gray.shape
    mask = np.zeros((height, width), np.uint8)
    cv2.polylines(mask, [eye_landmarks], True, 255, 2)
    cv2.fillPoly(mask, [eye_landmarks], 255)
    eye = cv2.bitwise_and(gray, gray, mask=mask)

    min_x = np.min(eye_landmarks[:, 0])
    max_x = np.max(eye_landmarks[:, 0])
    min_y = np.min(eye_landmarks[:, 1])
    max_y = np.max(eye_landmarks[:, 1])

    gray_eye = eye[min_y:max_y, min_x:max_x]
    _, threshold_eye = cv2.threshold(gray_eye, 70, 255, cv2.THRESH_BINARY)

    return gray_eye, threshold_eye


def get_crop_ref_center(eye_region):
    """
    return (ref_x, ref_y) : floats in crop-image pixel coordinates
    """
    min_x = float(np.min(eye_region[:, 0]))
    min_y = float(np.min(eye_region[:, 1]))
    ref_x = float(np.mean(eye_region[:, 0])) - min_x
    ref_y = float(np.mean(eye_region[:, 1])) - min_y
    return ref_x, ref_y


#detect pupil 
def _find_pupil(gray_eye):
    """
    Returns
    rect           : (x, y, w, h) bounding box of the pupil, or None.
    dark_mask : the cleaned binary mask
    """
    blurred = cv2.GaussianBlur(gray_eye, (7, 7), 0)


    eye_mask   = (gray_eye > 0).astype(np.uint8) * 255
    eye_pixels = blurred[eye_mask > 0]

    if eye_pixels.size == 0:
        return None, None, np.zeros_like(gray_eye)

    p20        = int(np.percentile(eye_pixels, 20))
    thresh_val = int(np.clip(p20, 15, 85))

    _, dark_mask = cv2.threshold(
        blurred, thresh_val, 255, cv2.THRESH_BINARY_INV
    )

    dark_mask = cv2.bitwise_and(dark_mask, dark_mask, mask=eye_mask)

    kernel    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    h, w      = gray_eye.shape
    min_area  = w * h * 0.02   
    max_area  = w * h * 0.50   
    valid     = [c for c in contours
                 if min_area < cv2.contourArea(c) < max_area]

    if not valid:
        return None, None, dark_mask

    pupil_contour = max(valid, key=cv2.contourArea)
    rect          = cv2.boundingRect(pupil_contour)
    return rect, pupil_contour, dark_mask


#find iris
def detect_iris(gray_eye):
    """ Returns
    pos        : (cx, cy) in gray_eye pixel coords, or None on failure.
    debug_mask : annotated binary mask for the debug window.
    """
    if gray_eye is None or gray_eye.size == 0:
        return None, np.zeros((1, 1), np.uint8)

    rect, pupil_contour, dark_mask = _find_pupil(gray_eye)

    if rect is None:
        return None, dark_mask

    M = cv2.moments(pupil_contour)
    if M["m00"] == 0:
        return None, dark_mask

    cx = int(M["m10"] / M["m00"])
    cy = int(M["m01"] / M["m00"])+2

    x, y, pw, ph = rect
    debug_mask = dark_mask.copy()
    cv2.rectangle(debug_mask, (x, y), (x + pw, y + ph), 128, 1)

    return (cx, cy), debug_mask


class IrisSmoother:
    """
  smooth outh iris movement
    """

    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self._pos  = None           

    def update(self, new_pos):
 
        if new_pos is None:
            return self._pos        

        if self._pos is None:
            self._pos = new_pos     
        else:
            self._pos = (
                int(self.alpha * new_pos[0] + (1 - self.alpha) * self._pos[0]),
                int(self.alpha * new_pos[1] + (1 - self.alpha) * self._pos[1]),
            )
        return self._pos

    def reset(self):
        self._pos = None


def calculate_gaze_angle(iris_pos, eye_shape, ref_center=None):
    """
    Returns
    -------
    angle_deg : float  (0°=right, 90°=down, 180°=left, −90°=up)
    (dx, dy)  : normalised offset, each in [−1, 1]
    """
    h, w = eye_shape
    cx, cy = ref_center if ref_center is not None else (w / 2, h / 2)

    raw_dx = iris_pos[0] - cx
    raw_dy = iris_pos[1] - cy

    dx = np.clip(raw_dx / (w / 2 + 1e-6), -1.0, 1.0)

    dy = np.clip(raw_dy / (h / 2 + 1e-6), -1.0, 1.0)

    angle_deg = degrees(atan2(dy, dx))
    return angle_deg, (dx, dy)


def get_gaze_label(dx, dy, h_threshold=0.45, v_threshold=0.40, up_threshold=0.50):
  
    if dy < 0:
        vert_thresh = up_threshold
    else:
        vert_thresh = v_threshold

    h_signal = abs(dx) - h_threshold
    v_signal = abs(dy) - vert_thresh

    if h_signal <= 0 and v_signal <= 0:
        return "CENTER"

    if h_signal >= v_signal:           # horizontal dominates 
        return "LEFT" if dx > 0 else "RIGHT"  
    else:                              # vertical dominates
        return "UP"   if dy < 0 else "DOWN"


#drawing
def draw_gaze_arrow(frame, eye_region, angle_deg, length=55):

    cx = int(np.mean(eye_region[:, 0]))
    cy = int(np.mean(eye_region[:, 1]))

    angle_rad = radians(angle_deg)
    end_x = int(cx + length * cos(angle_rad))
    end_y = int(cy + length * sin(angle_rad))

    cv2.arrowedLine(frame, (cx, cy), (end_x, end_y),
                    color=(0, 255, 0), thickness=2, tipLength=0.35)

    cv2.circle(frame, (cx, cy), 3, (0, 200, 0), -1)

    return cx, cy

def draw_iris_on_thresh(debug_mask, iris_pos, scale=5):

    vis = cv2.cvtColor(debug_mask, cv2.COLOR_GRAY2BGR)
    if iris_pos is not None:
        cv2.circle(vis, iris_pos, 3, (0, 0, 255), -1) 
        cv2.circle(vis, iris_pos, 6, (0, 255, 255), 1)
    return cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


def get_head_pose(landmarks, frame_shape):


    frame_h, frame_w = frame_shape[:2]

    def pt(i):
        return landmarks.part(i).x, landmarks.part(i).y

    left_eye_outer  = pt(36)   
    right_eye_outer = pt(45)   
    nose_tip        = pt(30)
    mouth_left      = pt(48)
    mouth_right     = pt(54)
    chin            = pt(8)

    eye_mid_x = (left_eye_outer[0] + right_eye_outer[0]) / 2.0
    eye_span  = abs(right_eye_outer[0] - left_eye_outer[0]) + 1e-6

    dx = (nose_tip[0] - eye_mid_x) / (eye_span / 2.0)

    eye_mid_y    = (left_eye_outer[1] + right_eye_outer[1]) / 2.0
    mouth_mid_y  = (mouth_left[1]     + mouth_right[1])     / 2.0
    face_height  = abs(mouth_mid_y - eye_mid_y) + 1e-6

    face_mid_y = (eye_mid_y + mouth_mid_y) / 2.0
    dy = (nose_tip[1] - face_mid_y) / (face_height / 2.0)

    H_THRESH  = 0.30   
    D_THRESH  = 0.25  
    U_THRESH  = 0.40   

    h_signal = abs(dx) - H_THRESH
    v_signal = (abs(dy) - (U_THRESH if dy < 0 else D_THRESH))

    if h_signal <= 0 and v_signal <= 0:
        return "CENTER"

    if h_signal >= v_signal:
        return "LEFT" if dx > 0 else "RIGHT"   
    else:
        return "UP" if dy < 0 else "DOWN"


# =====================================================================
#  PART 2 - MODEL (same encoding as the notebooks)
# =====================================================================
#   head_pose:      forward=0, right=1, left=2, down=3
#   gaze_direction: right-side=0, left-side=1, center=2
HEAD_MAP = {"CENTER": 0, "UP": 0, "RIGHT": 1, "LEFT": 2, "DOWN": 3}
GAZE_MAP = {"CENTER": 2, "RIGHT": 0, "LEFT": 1, "UP": 2, "DOWN": 2}

MODEL_NAMES = {               # .pkl file -> name in the drop-down list
    "svm_head_gaze.pkl": "SVM",
    "rf_head_gaze.pkl":  "Random Forest",
    "mlp_head_gaze.pkl": "MLP",
}
MODEL_ORDER = ["SVM", "Random Forest", "MLP", "TabPFN", "TabICL", "TabDPT"]
PRETRAINED_FILE = os.path.join(BASE_DIR, "pretrained_models.json")


class LookupModel:
    """A pretrained model (TabPFN / TabICL / TabDPT) in live mode.

    On a CPU these models need 10-20 seconds for ONE prediction, too slow for video.
    But the input has only 12 possible values (4 head poses x 3 gaze directions),
    so build_pretrained_models.py asked each model once for all 12 and saved the
    answers. Here we just look the answer up: same result, instantly."""
    classes_ = np.array([0, 1])

    def __init__(self, combos, p_cheating):
        self.table = {(int(h), int(g)): float(p) for (h, g), p in zip(combos, p_cheating)}

    def predict_proba(self, X):
        p = np.array([self.table.get((int(h), int(g)), 0.0) for h, g in np.asarray(X)])
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def load_pretrained_info():
    if not os.path.exists(PRETRAINED_FILE):
        return {}
    with open(PRETRAINED_FILE, encoding="utf-8") as f:
        return json.load(f)


def find_models(info):
    """{name: (kind, .pkl path or LookupModel)} for every model that is available."""
    models = {}
    for path in glob.glob(os.path.join(BASE_DIR, "*.pkl")):
        file = os.path.basename(path)
        models[MODEL_NAMES.get(file, file)] = ("trained from scratch", path)
    for name, probs in info.get("p_cheating", {}).items():
        if name not in models:
            models[name] = ("pretrained", LookupModel(info["combos"], probs))
    order = {n: i for i, n in enumerate(MODEL_ORDER)}
    return dict(sorted(models.items(), key=lambda kv: order.get(kv[0], 99)))


def find_landmarks_file():
    files = glob.glob(os.path.join(BASE_DIR, "shape_predictor_68_face_landmarks*.dat"))
    return files[0] if files else None


def predict_cheating(model, head_label, gaze_label):
    """Returns (is_cheating: bool, probability_of_cheating: float)."""
    x = pd.DataFrame([[HEAD_MAP.get(head_label, 0), GAZE_MAP.get(gaze_label, 2)]],
                     columns=["head_pose", "gaze_direction"])
    pred = int(model.predict(x)[0])
    p_cheat = pred
    if hasattr(model, "predict_proba"):
        classes = list(model.classes_)
        if 1 in classes:
            p_cheat = float(model.predict_proba(x)[0][classes.index(1)])
    return pred == 1, float(p_cheat)


# =====================================================================
#  PART 3 - ONE FRAME -> RESULT (the same steps as webcam() in the notebook)
# =====================================================================
def head_measurements(landmarks):
    """Head position from the eyes and nose ONLY (they do not move when you laugh or talk).

    The notebook's get_head_pose() also uses the mouth corners: a smile lifts them, so the
    nose looks lower and the head reads as DOWN. Here:
      side = how far the nose tip is from the middle of the eyes   (turning left / right)
      down = how far the nose tip is below the eye line            (nodding up / down)
    Both are divided by the eye distance, so they do not change when you sit closer/farther."""
    def pt(i):
        return landmarks.part(i).x, landmarks.part(i).y
    left_eye, right_eye, nose = pt(36), pt(45), pt(30)
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2.0
    eye_mid_y = (left_eye[1] + right_eye[1]) / 2.0
    eye_span = abs(right_eye[0] - left_eye[0]) + 1e-6
    side = (nose[0] - eye_mid_x) / (eye_span / 2.0)
    down = (nose[1] - eye_mid_y) / eye_span
    return side, down


class FrameAnalyzer:
    def __init__(self, landmarks_path):
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(landmarks_path)
        self.left_smoother = IrisSmoother(alpha=0.35)
        self.right_smoother = IrisSmoother(alpha=0.35)
        self.eye_threshold = 0.18        # how far the iris must move from YOUR center (set by "Eye sensitivity")
        self.reset()

    def reset(self):
        """Called at every Start: forget the old iris positions and calibrate again."""
        self.left_smoother.reset()
        self.right_smoother.reset()
        self.calib_samples = []          # eye positions while the student looks at the screen
        self.eye_center = None           # that student's own "looking straight" position
        self.head_samples = []           # head positions during the same 2 seconds
        self.head_center = None          # that student's own "head straight" position

    # how far the head must move from the student's own straight position
    HEAD_SIDE = 0.30                     # turning left / right (same value as the notebook)
    HEAD_DOWN = 0.06                     # nodding down
    HEAD_UP = 0.09                       # nodding up

    CALIB_FRAMES = 30                    # about 2 seconds of looking at the screen

    def analyze(self, frame, model):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # find faces on a half-size image (faster), then scale back up
        small = cv2.resize(gray, None, fx=0.5, fy=0.5)
        faces = [dlib.rectangle(r.left() * 2, r.top() * 2, r.right() * 2, r.bottom() * 2)
                 for r in self.detector(small, 0)]
        if not faces:                                  # small face -> try full size
            faces = list(self.detector(gray, 0))

        result = {"faces": len(faces), "head": "-", "gaze": "-",
                  "cheating": False, "p_cheat": 0.0, "debug": None}
        if not faces:
            self.reset()
            return frame, result

        # use the biggest face (the student closest to the camera)
        face = max(faces, key=lambda r: r.width() * r.height())
        # ignore tiny false detections (a face must be at least 1/4 the size of the main one)
        faces = [r for r in faces if r.width() * r.height() >= 0.25 * face.width() * face.height()]
        result["faces"] = len(faces)
        for other in faces:
            if other is not face:
                cv2.rectangle(frame, (other.left(), other.top()),
                              (other.right(), other.bottom()), (0, 165, 255), 2)

        landmarks = self.predictor(gray, face)

        # blinking
        left_ratio = get_blinking_ratio([36, 37, 38, 39, 40, 41], landmarks)
        right_ratio = get_blinking_ratio([42, 43, 44, 45, 46, 47], landmarks)
        blinking_ratio = (left_ratio + right_ratio) / 2

        # eyes -> iris
        left_region, right_region = get_eye_regions(landmarks)
        left_eye, _ = segment_eye(gray, left_region)
        right_eye, _ = segment_eye(gray, right_region)
        raw_left, left_mask = detect_iris(left_eye)
        raw_right, right_mask = detect_iris(right_eye)
        left_iris = self.left_smoother.update(raw_left)
        right_iris = self.right_smoother.update(raw_right)

        # gaze
        gaze_dx, gaze_dy, angles = [], [], []
        for iris, eye, region in ((left_iris, left_eye, left_region),
                                  (right_iris, right_eye, right_region)):
            if iris is not None and eye.size:
                angle, (dx, dy) = calculate_gaze_angle(
                    iris, eye.shape, ref_center=get_crop_ref_center(region))
                gaze_dx.append(dx); gaze_dy.append(dy); angles.append((region, angle))

        # ---- eye gaze, measured from this student's own center (calibration)
        # Every eye sits a little differently in the camera, so a fixed center does not work.
        # The first ~2 s after Start, the student looks at the screen and we learn their center.
        # Only left / right is decided: up / down are not used by the model.
        gaze, eye_offset = "CENTER", 0.0
        calibrating = self.eye_center is None or self.head_center is None
        side, down = head_measurements(landmarks)
        if self.head_center is None:
            self.head_samples.append((side, down))
            if len(self.head_samples) >= self.CALIB_FRAMES:
                self.head_center = tuple(np.median(self.head_samples, axis=0))
        if gaze_dx:
            dx = float(np.mean(gaze_dx))
            if self.eye_center is None:
                self.calib_samples.append(dx)
                if len(self.calib_samples) >= self.CALIB_FRAMES:
                    self.eye_center = float(np.median(self.calib_samples))
            else:
                eye_offset = dx - self.eye_center
                if abs(eye_offset) > self.eye_threshold:
                    gaze = "LEFT" if eye_offset > 0 else "RIGHT"     # same sign rule as get_gaze_label

        # ---- head pose, measured from this student's own straight position
        head = "CENTER"
        if self.head_center is not None:
            side_off = side - self.head_center[0]
            down_off = down - self.head_center[1]
            h_signal = abs(side_off) - self.HEAD_SIDE
            v_signal = (down_off - self.HEAD_DOWN) if down_off > 0 else (-down_off - self.HEAD_UP)
            if h_signal > 0 or v_signal > 0:
                if h_signal / self.HEAD_SIDE >= v_signal / self.HEAD_DOWN:
                    head = "LEFT" if side_off > 0 else "RIGHT"      # same sign rule as get_head_pose
                else:
                    head = "DOWN" if down_off > 0 else "UP"
        cheating, p_cheat = predict_cheating(model, head, gaze)

        # drawing on the video
        color = (0, 0, 255) if cheating else (0, 200, 0)
        cv2.rectangle(frame, (face.left(), face.top()), (face.right(), face.bottom()), color, 2)
        for region, angle in angles:
            draw_gaze_arrow(frame, region, angle)

        debug = None
        if left_eye.size and right_eye.size:
            debug = {
                "Left eye": cv2.resize(left_eye, None, fx=4, fy=4),
                "Right eye": cv2.resize(right_eye, None, fx=4, fy=4),
                "Left pupil": draw_iris_on_thresh(left_mask, left_iris, 4),
                "Right pupil": draw_iris_on_thresh(right_mask, right_iris, 4),
            }

        if calibrating:                  # no verdict while learning the eye center
            cheating, p_cheat = False, 0.0
        result.update(head=head, gaze=gaze, cheating=cheating, p_cheat=p_cheat, debug=debug,
                      calibrating=calibrating, eye_offset=eye_offset,
                      calib_progress=min(min(len(self.calib_samples), len(self.head_samples))
                                         / self.CALIB_FRAMES, 1.0))
        return frame, result


# =====================================================================
#  PART 4 - VIDEO THREAD (keeps the window responsive)
# =====================================================================
class VideoWorker(QThread):
    frame_ready = Signal(QImage, dict)
    failed = Signal(str)

    def __init__(self, source, analyzer, model):
        super().__init__()
        self.source = source            # camera number or video file path
        self.analyzer = analyzer
        self.model = model
        self._running = True

    def set_model(self, model):
        self.model = model

    def stop(self):
        self._running = False

    def run(self):
        if isinstance(self.source, int) and sys.platform.startswith("win"):
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)   # opens faster on Windows
        else:
            cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.failed.emit(f"Could not open {'camera ' + str(self.source) if isinstance(self.source, int) else self.source}")
            return

        is_file = not isinstance(self.source, int)
        frame_delay = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25) if is_file else 0
        self.analyzer.reset()
        last = time.time()

        while self._running:
            ok, frame = cap.read()
            if not ok:
                if is_file:                       # end of video file
                    self.failed.emit("END")
                break
            t0 = time.time()
            drawn, result = self.analyzer.analyze(frame, self.model)

            now = time.time()
            result["fps"] = 1.0 / max(now - last, 1e-6)
            last = now

            rgb = cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            image = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self.frame_ready.emit(image, result)

            if is_file:                           # play files at their real speed
                time.sleep(max(0, frame_delay - (time.time() - t0)))

        cap.release()


# =====================================================================
#  PART 5 - THE WINDOW
# =====================================================================
STYLE = """
QWidget { background: #0f172a; color: #e2e8f0; font-family: 'Segoe UI', Arial; font-size: 14px; }
QGroupBox { border: 1px solid #334155; border-radius: 10px; margin-top: 14px; padding: 10px; font-weight: bold; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #93c5fd; }
QPushButton { background: #1e293b; border: 1px solid #475569; border-radius: 8px; padding: 8px 14px; }
QPushButton:hover { background: #334155; }
QPushButton:disabled { color: #64748b; border-color: #334155; }
QPushButton#start { background: #15803d; border: none; font-weight: bold; }
QPushButton#start:hover { background: #16a34a; }
QPushButton#stop { background: #b91c1c; border: none; font-weight: bold; }
QPushButton#stop:hover { background: #dc2626; }
QPushButton#start:disabled, QPushButton#stop:disabled { background: #334155; color: #64748b; }
QComboBox, QSpinBox, QDoubleSpinBox { background: #1e293b; border: 1px solid #475569; border-radius: 6px; padding: 4px 8px; }
QProgressBar { background: #1e293b; border: 1px solid #475569; border-radius: 6px; text-align: center; height: 18px; }
QProgressBar::chunk { border-radius: 5px; background: #ef4444; }
QTableWidget { background: #111827; gridline-color: #334155; border: 1px solid #334155; border-radius: 6px; }
QHeaderView::section { background: #1e293b; color: #93c5fd; border: none; padding: 4px; }
QCheckBox { spacing: 8px; }
QLabel#title { font-size: 22px; font-weight: bold; color: #f8fafc; }
QLabel#subtitle { color: #94a3b8; }
QLabel#video { background: #020617; border: 1px solid #334155; border-radius: 10px; color: #64748b; font-size: 16px; }
QLabel#value { font-weight: bold; color: #f8fafc; font-size: 15px; }
QLabel#note { color: #94a3b8; font-size: 12px; }
QTabWidget::pane { border: none; border-top: 1px solid #334155; }
QTabBar::tab { background: #1e293b; padding: 8px 22px; min-width: 150px; border-top-left-radius: 8px; border-top-right-radius: 8px; margin-right: 4px; color: #94a3b8; }
QTabBar::tab:selected { background: #334155; color: #f8fafc; font-weight: bold; }
"""

BANNER = {   # state -> (text, background)
    "idle":     ("STOPPED",          "#334155"),
    "ok":       ("NOT CHEATING",     "#15803d"),
    "suspect":  ("SUSPICIOUS...",    "#ca8a04"),
    "cheating": ("CHEATING",         "#b91c1c"),
    "noface":   ("NO FACE DETECTED", "#475569"),
    "calib":    ("LOOK AT THE SCREEN…", "#1d4ed8"),
}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Exam Cheating Detector")
        self.resize(1280, 800)

        landmarks = find_landmarks_file()
        if landmarks is None:
            QMessageBox.critical(self, "Missing file",
                                 "shape_predictor_68_face_landmarks.dat was not found.\n"
                                 "Put it in the same folder as this script.")
            sys.exit(1)
        self.analyzer = FrameAnalyzer(landmarks)
        self.info = load_pretrained_info()
        self.models = find_models(self.info)
        if not self.models:
            QMessageBox.critical(self, "No model",
                                 "No model found next to this script\n"
                                 "(for example svm_head_gaze.pkl).")
            sys.exit(1)
        self.loaded = {}             # name -> loaded model (cache)
        self.worker = None
        self.records = []           # rows of the alerts log (for the CSV report)

        self._build_ui()
        self._reset_session()
        self._set_banner("idle")

        self.clock = QTimer(self)
        self.clock.timeout.connect(self._update_clock)
        self.clock.start(500)

    # ----------------------------------------------------------- layout
    def _build_ui(self):
        root = QWidget(); self.setCentralWidget(root)
        outer = QVBoxLayout(root); outer.setContentsMargins(16, 10, 16, 10)

        # header
        title = QLabel("Exam Cheating Detector"); title.setObjectName("title")
        subtitle = QLabel("Head pose + eye gaze  →  machine-learning model  →  verdict, live")
        subtitle.setObjectName("subtitle")
        outer.addWidget(title); outer.addWidget(subtitle)

        tabs = QTabWidget(); outer.addWidget(tabs, 1)
        tabs.tabBar().setUsesScrollButtons(False); tabs.tabBar().setElideMode(Qt.ElideNone)
        live_tab = QWidget(); tabs.addTab(live_tab, "Live detection")
        tabs.addTab(self._build_comparison_tab(), "Model comparison")

        body = QHBoxLayout(live_tab); body.setContentsMargins(4, 10, 4, 4); body.setSpacing(14)

        # ================= left column: banner, small video, eye debug
        left_panel = QWidget(); left_panel.setFixedWidth(520); body.addWidget(left_panel)
        left = QVBoxLayout(left_panel); left.setContentsMargins(0, 0, 0, 0)
        self.banner = QLabel(); self.banner.setAlignment(Qt.AlignCenter); self.banner.setFixedHeight(56)
        left.addWidget(self.banner)

        self.video = QLabel("Press  ▶ Start\nto open the camera"); self.video.setObjectName("video")
        self.video.setAlignment(Qt.AlignCenter)
        self.video.setFixedSize(520, 280)                    # small camera -> more room for text
        left.addWidget(self.video, 0, Qt.AlignHCenter)

        # event log
        log_box = QGroupBox("Alerts log"); ll = QVBoxLayout(log_box)
        self.log = QTableWidget(0, 4)
        self.log.setHorizontalHeaderLabels(["Time", "Event", "Details", "Duration"])
        hh = self.log.horizontalHeader()
        for col, width in ((0, 80), (1, 125), (3, 75)):
            hh.setSectionResizeMode(col, QHeaderView.Fixed); self.log.setColumnWidth(col, width)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        self.log.setMinimumHeight(100)
        self.log.verticalHeader().setVisible(False)
        self.log.setEditTriggers(QTableWidget.NoEditTriggers)
        ll.addWidget(self.log)
        left.addWidget(log_box, 1)


        # ================= right column: everything else (wide, readable)
        right = QVBoxLayout(); body.addLayout(right, 1)

        # settings
        settings = QGroupBox("Settings"); g = QGridLayout(settings)
        g.setColumnStretch(1, 1)
        g.addWidget(QLabel("Model:"), 0, 0)
        self.model_combo = QComboBox()
        for name, (kind, _) in self.models.items():
            self.model_combo.addItem(f"{name}   —   {kind}", name)
        if "SVM" in self.models:
            self.model_combo.setCurrentIndex(self.model_combo.findData("SVM"))
        self.model_combo.currentIndexChanged.connect(lambda _: self._model_changed(self.model_combo.currentData()))
        g.addWidget(self.model_combo, 0, 1, 1, 2)
        self.model_note = QLabel(); self.model_note.setWordWrap(True); self.model_note.setObjectName("note")
        g.addWidget(self.model_note, 1, 1, 1, 2)

        g.addWidget(QLabel("Camera:"), 2, 0)
        self.cam_spin = QSpinBox(); self.cam_spin.setRange(0, 9); self.cam_spin.setPrefix("Camera ")
        self.cam_spin.setToolTip("0 = the laptop camera. If it does not open, try 1.")
        g.addWidget(self.cam_spin, 2, 1, 1, 2)

        g.addWidget(QLabel("Eye sensitivity:"), 4, 0)
        self.eye_combo = QComboBox()
        for text, thr in (("Low  (big eye movements only)", 0.28),
                          ("Medium", 0.18),
                          ("High  (small eye movements)", 0.12)):
            self.eye_combo.addItem(text, thr)
        self.eye_combo.setCurrentIndex(1)
        self.eye_combo.currentIndexChanged.connect(
            lambda _: setattr(self.analyzer, "eye_threshold", self.eye_combo.currentData()))
        g.addWidget(self.eye_combo, 4, 1, 1, 2)
        calib_note = QLabel("After Start, look straight at the screen for 2 seconds: it learns your normal head and eye position.")
        calib_note.setObjectName("note"); calib_note.setWordWrap(True)
        g.addWidget(calib_note, 5, 1, 1, 2)

        g.addWidget(QLabel("Alert after:"), 3, 0)
        self.alert_spin = QDoubleSpinBox(); self.alert_spin.setRange(0.0, 5.0); self.alert_spin.setSingleStep(0.5)
        self.alert_spin.setValue(1.0); self.alert_spin.setSuffix(" s of cheating")
        self.alert_spin.setToolTip("A short glance is 'Suspicious'. It becomes an alert only if it lasts this long.")
        g.addWidget(self.alert_spin, 3, 1, 1, 2)

        right.addWidget(settings)

        # buttons
        row = QHBoxLayout()
        self.start_btn = QPushButton("▶  Start"); self.start_btn.setObjectName("start")
        self.stop_btn = QPushButton("■  Stop"); self.stop_btn.setObjectName("stop"); self.stop_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start); self.stop_btn.clicked.connect(self.stop)
        for b in (self.start_btn, self.stop_btn):
            b.setMinimumHeight(40); row.addWidget(b)
        right.addLayout(row)

        # live + session side by side
        info_row = QHBoxLayout()
        self.lbl = {}
        live = QGroupBox("Live"); lg = QGridLayout(live)
        for i, (key, text) in enumerate([("head", "Head pose"), ("gaze", "Eye gaze"),
                                         ("faces", "Faces"), ("fps", "FPS")]):
            lg.addWidget(QLabel(text + ":"), i, 0)
            v = QLabel("-"); v.setObjectName("value"); self.lbl[key] = v
            lg.addWidget(v, i, 1)
        lg.addWidget(QLabel("P(cheating):"), 4, 0)
        self.prob_bar = QProgressBar(); self.prob_bar.setRange(0, 100)
        lg.addWidget(self.prob_bar, 4, 1)
        lg.setColumnStretch(1, 1)
        info_row.addWidget(live, 1)

        stats = QGroupBox("Session"); sg = QGridLayout(stats)
        for i, (key, text) in enumerate([("time", "Duration"), ("alerts", "Alerts"),
                                         ("pct", "Time cheating"), ("model", "Model")]):
            sg.addWidget(QLabel(text + ":"), i, 0)
            v = QLabel("-"); v.setObjectName("value"); self.lbl[key] = v
            sg.addWidget(v, i, 1)
        sg.setColumnStretch(1, 1); sg.setRowStretch(4, 1)
        info_row.addWidget(stats, 1)
        right.addLayout(info_row)

        row2 = QHBoxLayout()
        export = QPushButton("💾  Export alerts report (CSV)"); export.clicked.connect(self._export)
        clear = QPushButton("Clear alerts log"); clear.clicked.connect(self._clear_log)
        for b in (export, clear):
            b.setMinimumHeight(40); row2.addWidget(b)
        right.addLayout(row2)

        right.addStretch(1)

        self._model_changed(self.model_combo.currentData())
        n_pre = sum(1 for k, _ in self.models.values() if k == "pretrained")
        self.statusBar().showMessage(f"Ready — {len(self.models)} models "
                                     f"({len(self.models) - n_pre} trained from scratch, {n_pre} pretrained)")

    # ----------------------------------------------------------- comparison tab
    def _build_comparison_tab(self):
        tab = QWidget(); lay = QVBoxLayout(tab); lay.setContentsMargins(8, 12, 8, 8)
        metrics = self.info.get("metrics")
        if not metrics:
            msg = QLabel("pretrained_models.json was not found.\n"
                         "Run build_pretrained_models.py once to create it.")
            msg.setAlignment(Qt.AlignCenter); lay.addWidget(msg)
            return tab

        intro = QLabel("All six models were tested on the same 852 test rows "
                       "(80/20 split, random_state = 42).")
        intro.setObjectName("subtitle"); lay.addWidget(intro)

        names = [n for n in MODEL_ORDER if n in metrics] + [n for n in metrics if n not in MODEL_ORDER]
        rows = list(next(iter(metrics.values())).keys())
        speed = self.info.get("ms_per_frame", {})
        table = QTableWidget(len(rows) + 2, len(names))
        table.setHorizontalHeaderLabels(
            [f"{n}\n({'pretrained' if n in ('TabPFN', 'TabICL', 'TabDPT') else 'from scratch'})" for n in names])
        table.setVerticalHeaderLabels(rows + ["Time per frame (CPU)", "Live in GUI"])
        for c, n in enumerate(names):
            for r, m in enumerate(rows):
                item = QTableWidgetItem(f"{metrics[n][m]:.4f}"); item.setTextAlignment(Qt.AlignCenter)
                table.setItem(r, c, item)
            ms = speed.get(n)
            t = "-" if ms is None else (f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s")
            item = QTableWidgetItem(t); item.setTextAlignment(Qt.AlignCenter)
            item.setForeground(QColor("#f87171" if ms and ms >= 1000 else "#4ade80"))
            table.setItem(len(rows), c, item)
            pre = n in ("TabPFN", "TabICL", "TabDPT")
            item = QTableWidgetItem("answers precomputed" if pre else "runs directly")
            item.setTextAlignment(Qt.AlignCenter); table.setItem(len(rows) + 1, c, item)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.horizontalHeader().setMinimumHeight(48)
        table.setEditTriggers(QTableWidget.NoEditTriggers)
        table.setFixedHeight(table.horizontalHeader().height() + 2 +
                             sum(table.rowHeight(r) for r in range(table.rowCount())) + 60)
        lay.addWidget(table)

        box = QGroupBox("Conclusion"); bl = QVBoxLayout(box)
        text = QLabel(
            "• All six models reach the same scores: Accuracy 0.88, Precision 1.00, Recall 0.74.\n"
            "• Reason: with only two features (4 head poses × 3 gaze directions) there are just 12 possible "
            "inputs, so every model learns the same rule. The limit comes from the features, not from the model.\n"
            "• Precision 1.00 means a CHEATING verdict is always right; Recall 0.74 means about 1 in 4 "
            "cheating cases looks like 'forward + center' and is missed.\n"
            "• The pretrained models need 10–20 s per frame on a CPU, so for live video their answers for the "
            "12 inputs are computed once and looked up. The models trained from scratch run in about 1 ms.")
        text.setWordWrap(True); text.setStyleSheet("font-size:14px; line-height:150%;")
        bl.addWidget(text); lay.addWidget(box); lay.addStretch(1)
        return tab

    # ----------------------------------------------------------- actions
    def _get_model(self, name):
        if name not in self.loaded:
            kind, source = self.models[name]
            if kind == "pretrained":
                self.loaded[name] = source                 # LookupModel, already in memory
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")        # sklearn version warnings
                    self.loaded[name] = joblib.load(source)
        return self.loaded[name]

    def _model_changed(self, name):
        kind = self.models[name][0]
        ms = self.info.get("ms_per_frame", {}).get(name)
        if kind == "pretrained":
            slow = f"{ms / 1000:.0f} s" if ms else "several seconds"
            note = (f"Pretrained foundation model. It needs about {slow} per frame on a CPU, "
                    f"so its answers for the 12 possible inputs were computed once and are looked up live.")
        else:
            note = "Trained from scratch on our dataset" + (f" · {ms:.0f} ms per frame." if ms else ".")
        self.model_note.setText(note)
        if self.worker:
            self.worker.set_model(self._get_model(name))
            self._add_log("Model changed", name, "")
        self.lbl["model"].setText(name)

    def start(self):
        source = self.cam_spin.value()

        self._reset_session()
        name = self.model_combo.currentData()
        self.lbl["model"].setText(name)
        self.analyzer.eye_threshold = self.eye_combo.currentData()
        self.worker = VideoWorker(source, self.analyzer, self._get_model(name))
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()
        self.session_start = time.time()
        self.start_btn.setEnabled(False); self.stop_btn.setEnabled(True)
        self.cam_spin.setEnabled(False)
        self._add_log("Session started", name, "")
        self.statusBar().showMessage("Running…")

    def stop(self):
        if self.worker:
            self.worker.stop(); self.worker.wait(2000); self.worker = None
        self._close_alert()
        if self.session_start:
            self._add_log("Session stopped", f"{self.alerts} alert(s)", self._fmt(time.time() - self.session_start))
        self.session_start = None
        self.start_btn.setEnabled(True); self.stop_btn.setEnabled(False)
        self.cam_spin.setEnabled(True)
        self._set_banner("idle")
        self.statusBar().showMessage("Stopped")

    def _on_failed(self, message):
        self.stop()
        if message == "END":
            self.statusBar().showMessage("Video finished")
        else:
            QMessageBox.warning(self, "Camera", message)

    # ----------------------------------------------------------- every frame
    def _on_frame(self, image, r):
        pix = QPixmap.fromImage(image).scaled(self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video.setPixmap(pix)

        self.lbl["head"].setText("calibrating…" if r.get("calibrating") and r["faces"] else r["head"])
        if r.get("calibrating") and r["faces"]:
            self.lbl["gaze"].setText(f"calibrating… {int(r['calib_progress'] * 100)}%")
        else:
            self.lbl["gaze"].setText(f"{r['gaze']}   (offset {r.get('eye_offset', 0):+.2f})" if r["faces"] else "-")
        self.lbl["faces"].setText(str(r["faces"]) + ("  ⚠ more than one!" if r["faces"] > 1 else ""))
        self.lbl["fps"].setText(f"{r['fps']:.0f}")
        self.prob_bar.setValue(int(round(r["p_cheat"] * 100)))

        now = time.time()
        dt = min(now - self.prev_t, 0.5) if self.prev_t else 0
        self.prev_t = now

        if r["faces"] == 0:
            self.cheat_since = None
            self._close_alert()
            self._set_banner("noface")
        elif r.get("calibrating"):
            self._set_banner("calib")
        else:
            self.face_time += dt
            if r["cheating"]:
                self.cheat_time += dt
                if self.cheat_since is None:
                    self.cheat_since = now
                if now - self.cheat_since >= self.alert_spin.value():
                    if not self.in_alert:
                        self._open_alert(r)
                    self._set_banner("cheating")
                else:
                    self._set_banner("suspect")
            else:
                self.cheat_since = None
                self._close_alert()
                self._set_banner("ok")


    # ----------------------------------------------------------- alerts
    def _open_alert(self, r):
        self.in_alert = True
        self.alerts += 1
        self.alert_start = self.cheat_since
        self.alert_row = self._add_log("⚠ CHEATING", f"{r['head']} / {r['gaze']}", "…")
        QApplication.beep()

    def _close_alert(self):
        if self.in_alert:
            self.in_alert = False
            item = self.log.item(self.alert_row, 3)
            if item:
                item.setText(self._fmt(time.time() - self.alert_start))
                self.records[self.alert_row][3] = item.text()

    # ----------------------------------------------------------- helpers
    def _reset_session(self):
        self.session_start = None
        self.prev_t = None
        self.face_time = 0.0
        self.cheat_time = 0.0
        self.cheat_since = None
        self.in_alert = False
        self.alerts = 0
        self.alert_row = -1
        self.alert_start = 0
        self.lbl["alerts"].setText("0"); self.lbl["pct"].setText("0 %"); self.lbl["time"].setText("00:00")

    def _update_clock(self):
        if self.session_start:
            self.lbl["time"].setText(self._fmt(time.time() - self.session_start))
            pct = 100 * self.cheat_time / self.face_time if self.face_time else 0
            self.lbl["pct"].setText(f"{pct:.0f} %")
            self.lbl["alerts"].setText(str(self.alerts))

    def _set_banner(self, state):
        if getattr(self, "_banner_state", None) == state:
            return
        self._banner_state = state
        text, bg = BANNER[state]
        self.banner.setText(text)
        self.banner.setStyleSheet(f"background:{bg}; color:white; font-size:26px; font-weight:bold;"
                                  f"border-radius:12px; letter-spacing:2px;")

    def _add_log(self, event, details, duration):
        row = self.log.rowCount(); self.log.insertRow(row)
        values = [datetime.now().strftime("%H:%M:%S"), event, details, duration]
        for col, v in enumerate(values):
            item = QTableWidgetItem(v)
            if event.startswith("⚠"):
                item.setForeground(QColor("#f87171"))
            self.log.setItem(row, col, item)
        self.log.scrollToBottom()
        self.records.append(values)
        return row

    def _clear_log(self):
        self.log.setRowCount(0); self.records = []; self.alert_row = -1

    def _export(self):
        if not self.records:
            QMessageBox.information(self, "Report", "The log is empty.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save report",
                                              f"cheating_report_{datetime.now():%Y%m%d_%H%M}.csv", "CSV (*.csv)")
        if path:
            pd.DataFrame(self.records, columns=["time", "event", "details", "duration"]).to_csv(path, index=False)
            self.statusBar().showMessage(f"Report saved: {path}", 5000)

    @staticmethod
    def _to_pixmap(img):
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        h, w, _ = rgb.shape
        return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())

    @staticmethod
    def _fmt(seconds):
        m, s = divmod(int(seconds), 60)
        return f"{m:02d}:{s:02d}"

    def closeEvent(self, event):
        if self.worker:
            self.worker.stop(); self.worker.wait(2000)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.showMaximized()          # fits any screen size / Windows scaling
    sys.exit(app.exec())
