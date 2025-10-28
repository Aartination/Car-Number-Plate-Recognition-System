# main.py
import os
import cv2
import numpy as np
import sqlite3
import time
from datetime import datetime
import json
import re
from collections import defaultdict
from ultralytics import YOLO
import easyocr
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import argparse
from pathlib import Path

# Auto-create necessary folders
os.makedirs('outputs/plate_crops', exist_ok=True)
os.makedirs('outputs/cars', exist_ok=True)
os.makedirs('outputs/full_frames', exist_ok=True)

# Initialize SQLite database
conn = sqlite3.connect('anpr.db', check_same_thread=False)
c = conn.cursor()
c.execute('''CREATE TABLE IF NOT EXISTS detections
             (id INTEGER PRIMARY KEY AUTOINCREMENT,
              timestamp TEXT,
              plate_text TEXT,
              plate_conf REAL,
              car_make_model TEXT,
              car_conf REAL,
              track_id INTEGER,
              full_frame_path TEXT,
              plate_crop_path TEXT,
              car_crop_path TEXT,
              metadata TEXT)''')
conn.commit()

# Device and CLI configuration
parser = argparse.ArgumentParser(description='ANPR System')
parser.add_argument('--video', help='Path to a video file to process (overrides camera index).')
parser.add_argument('--camera', type=int, default=0, help='Camera index to use when --video is not provided (default 0).')
parser.add_argument('--force-cpu', action='store_true', help='Force CPU usage for models and OCR')
parser.add_argument('--test-mode', action='store_true', help='Use generic detectors and CPU OCR for quick testing (no custom plate model required)')
parser.add_argument('--backend', choices=['auto', 'dshow', 'msmf', 'vfw', 'ffmpeg', 'any'], default='auto',
                    help='Video capture backend to use for camera devices (default: auto)')
parser.add_argument('--reconnect-attempts', type=int, default=5, help='Number of times to try to reconnect when camera disconnects')
parser.add_argument('--reconnect-interval', type=float, default=2.0, help='Seconds between reconnect attempts')
args = parser.parse_args()

device = 'cpu' if args.force_cpu else ('cuda' if torch.cuda.is_available() else 'cpu')

# Load YOLO models
# For vehicles: Use standard YOLOv8n for car detection (class_id=2 for 'car').
vehicle_model = YOLO('yolov8n.pt')

# For license plates: try to use a custom model if it exists; otherwise fall back to yolov8n for testing.
if args.test_mode:
    print("Test mode: using 'yolov8n.pt' for plate detection and CPU EasyOCR to simplify required dependencies.")
    plate_model = YOLO('yolov8n.pt')
else:
    if Path('license_plate_yolo.pt').exists():
        plate_model = YOLO('license_plate_yolo.pt')
    else:
        print("Warning: 'license_plate_yolo.pt' not found; falling back to 'yolov8n.pt' for plate detection.")
        plate_model = YOLO('yolov8n.pt')

# EasyOCR reader (GPU if available unless forced to CPU or running in test-mode)
use_ocr_gpu = (device == 'cuda') and (not args.force_cpu) and (not args.test_mode)
reader = easyocr.Reader(['en'], gpu=use_ocr_gpu)

# Car Make/Model Classifier (ResNet50 placeholder for Stanford Cars dataset)
# Stanford Cars has 196 classes (make + model). Train/fine-tune on the dataset (http://ai.stanford.edu/~jkrause/cars/car_dataset.html)
# Download pre-trained weights (e.g., from your training or a repo) as 'car_classifier.pth' and class labels as 'car_classes.txt'.
# To train: Use PyTorch, replace fc layer, train on dataset.
class CarClassifier(nn.Module):
    def __init__(self, num_classes=196):
        super(CarClassifier, self).__init__()
        self.model = models.resnet50(pretrained=True)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
        # TODO: Uncomment and adjust to load your trained weights
        # self.model.load_state_dict(torch.load('car_classifier.pth', map_location=device))
        # self.model.to(device)
        # self.classes = [line.strip() for line in open('car_classes.txt', 'r')]
        self.model.to(device)
        self.model.eval()
        # Dummy classes for now (replace with actual)
        self.classes = ['Unknown'] * num_classes

    def forward(self, x):
        return self.model(x)

car_classifier = CarClassifier()

# Image transforms for classification
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def classify_car(crop):
    """Classify car make/model using the pre-trained ResNet."""
    if crop.size == 0:
        return 'Unknown', 0.0
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_crop)
    input_tensor = transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = car_classifier(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
        make_model = car_classifier.classes[pred.item()]
        return make_model, conf.item()

# Preprocess plate for OCR (grayscale, denoising, thresholding)
# TODO: For perspective correction, detect corners using contours (e.g., find largest quad) and apply cv2.getPerspectiveTransform.
# Example: corners = cv2.approxPolyDP(contour, 0.02 * perimeter, True); then warp.
def preprocess_for_ocr(img):
    """Preprocess plate image for better OCR accuracy."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Denoising
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    # Thresholding
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Check size (skip if too small)
    h, w = thresh.shape
    if w < 100 or h < 20:
        return None
    return thresh

def perform_ocr(plate_crop):
    """Perform OCR on plate crop with validation."""
    if plate_crop.size == 0:
        return '', 0.0
    preprocessed = preprocess_for_ocr(plate_crop)
    if preprocessed is not None:
        ocr_results = reader.readtext(preprocessed, detail=1, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -')
    else:
        ocr_results = reader.readtext(plate_crop, detail=1, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -')
    if not ocr_results:
        return '', 0.0
    # Select best result
    best = max(ocr_results, key=lambda x: x[2])
    text = best[1].upper().strip()
    # Clean and validate (adjust regex for your country's plate format, e.g., US: r'^[A-Z]{3}-[0-9]{3}$')
    text = re.sub(r'[^A-Z0-9\s-]', '', text)
    if len(text) < 3 or len(text) > 15:
        return '', 0.0
    return text, best[2]

def compute_iou(box1, box2):
    """Compute IoU between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 - x1 < 0 or y2 - y1 < 0:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

# Dictionaries for state management
classified = {}  # track_id: (make_model, conf)
smoothing = defaultdict(lambda: {'text': None, 'conf': 0.0, 'count': 0})  # track_id: plate smoothing
saved = set()  # track_ids that have been saved to DB

# Real-time loop
src = args.video if args.video else args.camera

def open_capture(source, backend_choice='auto'):
    """Open cv2.VideoCapture with a chosen backend or try multiple backends.

    source: int (camera index) or path (video file)
    backend_choice: 'auto' or one of ['dshow','msmf','vfw','ffmpeg','any']
    Returns (cap, backend_used_str) where cap is a VideoCapture or None.
    """
    backends = []
    # Map friendly names to OpenCV backend constants
    name_map = {
        'dshow': cv2.CAP_DSHOW,
        'msmf': cv2.CAP_MSMF,
        'vfw': cv2.CAP_VFW,
        'ffmpeg': cv2.CAP_FFMPEG,
        'any': cv2.CAP_ANY,
    }
    if backend_choice == 'auto':
        # Try DirectShow (best for many USB cameras on Windows), then MSMF, then any
        backends = ['dshow', 'msmf', 'any']
    else:
        backends = [backend_choice]

    # If source is a file path, just try default open (backends ignored)
    if isinstance(source, str):
        cap = cv2.VideoCapture(source)
        return (cap, 'file') if cap.isOpened() else (None, None)

    for b in backends:
        flag = name_map.get(b, cv2.CAP_ANY)
        cap = cv2.VideoCapture(int(source), flag)
        if cap.isOpened():
            return cap, b
    return None, None

cap, backend_used = open_capture(src, backend_choice=args.backend)
if cap is None or not cap.isOpened():
    print(f"Error: Could not open video source: {src} with backend '{args.backend}'. Tried common backends.")
    exit()
else:
    if backend_used != 'file':
        print(f"Opened camera index {src} using backend: {backend_used}")
    else:
        print(f"Opened video file: {src}")

# Reconnect configuration (useful when external/mobile camera disconnects)
reconnect_attempts = args.reconnect_attempts
reconnect_interval = args.reconnect_interval

print("ANPR System started. Press 'Q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Warning: Failed to capture frame. Attempting to reconnect...")
        # Try to reconnect if it's a camera index (not a file)
        if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
            attempts = 0
            success = False
            while attempts < reconnect_attempts and not success:
                attempts += 1
                print(f"Reconnect attempt {attempts}/{reconnect_attempts}...")
                # Release existing and try to reopen
                try:
                    cap.release()
                except Exception:
                    pass
                time.sleep(reconnect_interval)
                cap, backend_used = open_capture(src, backend_choice=args.backend)
                if cap is not None and cap.isOpened():
                    print("Reconnected to camera.")
                    success = True
                    break
            if not success:
                print(f"Failed to reconnect after {reconnect_attempts} attempts. Exiting.")
                break
            else:
                continue
        else:
            print("Video file ended or cannot be read. Exiting.")
            break

    # Optional: Resize frame for performance (target ~640x480 for >15 FPS)
    h, w = frame.shape[:2]
    if w > 1280:
        scale = 1280 / w
        new_w = 1280
        new_h = int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h))

    # Track cars (class 2)
    vehicle_results = vehicle_model.track(frame, persist=True, classes=[2], verbose=False, conf=0.5)
    car_detections = []
    for r in vehicle_results:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                track_id = int(box.id[0].cpu().numpy()) if box.id is not None else -1
                conf = float(box.conf[0].cpu().numpy())
                car_detections.append({
                    'box': [x1, y1, x2, y2],
                    'track_id': track_id,
                    'conf': conf
                })
                # Draw car bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                if track_id != -1:
                    cv2.putText(frame, f'Car ID: {track_id}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Detect and track plates (assume class 0; adjust if your model uses different)
    plate_results = plate_model.track(frame, persist=True, classes=[0], verbose=False, conf=0.5)
    associated_plates = {}  # track_id: {'box': [...], 'conf': float}
    for pr in plate_results:
        if pr.boxes is not None:
            for pbox in pr.boxes:
                px1, py1, px2, py2 = map(int, pbox.xyxy[0].cpu().numpy())
                pconf = float(pbox.conf[0].cpu().numpy())
                pbox_list = [px1, py1, px2, py2]
                # Associate to best overlapping car
                best_iou = 0.0
                best_track = None
                for car in car_detections:
                    iou = compute_iou(pbox_list, car['box'])
                    if iou > best_iou:
                        best_iou = iou
                        best_track = car['track_id']
                if best_iou > 0.1:  # Association threshold
                    # Keep the best plate per car
                    if best_track not in associated_plates or compute_iou(pbox_list, associated_plates[best_track]['box']) < best_iou:
                        associated_plates[best_track] = {'box': pbox_list, 'conf': pconf}
                    # Draw plate bounding box
                    cv2.rectangle(frame, (px1, py1), (px2, py2), (0, 0, 255), 2)

    # Process associations: OCR and temporal smoothing
    for track_id, plate_info in associated_plates.items():
        px1, py1, px2, py2 = plate_info['box']
        plate_crop = frame[py1:py2, px1:px2]
        ocr_text, ocr_conf = perform_ocr(plate_crop)
        if ocr_text:
            current = smoothing[track_id]
            if current['text'] == ocr_text:
                current['count'] += 1
                current['conf'] = max(current['conf'], ocr_conf)
            else:
                current['text'] = ocr_text
                current['conf'] = ocr_conf
                current['count'] = 1
            # Overlay plate text on car box
            car = next((c for c in car_detections if c['track_id'] == track_id), None)
            if car:
                cx1, cy1 = car['box'][0], car['box'][1]
                cv2.putText(frame, f'Plate: {current["text"]} ({current["conf"]:.2f})', (cx1, cy1 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            # Check for confirmation (3 frames) and save if new
            if current['count'] >= 3 and track_id not in saved:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
                full_path = f'outputs/full_frames/{timestamp}_{track_id}.jpg'
                plate_path = f'outputs/plate_crops/{timestamp}_{track_id}.jpg'
                car_path = f'outputs/cars/{timestamp}_{track_id}.jpg'

                # Save full frame
                cv2.imwrite(full_path, frame)

                # Save plate crop
                cv2.imwrite(plate_path, plate_crop)

                # Save car crop
                cx1, cy1, cx2, cy2 = car['box']
                car_crop = frame[cy1:cy2, cx1:cx2]
                cv2.imwrite(car_path, car_crop)

                # Get make/model (classify if not done)
                if track_id not in classified:
                    make_model, car_conf = classify_car(car_crop)
                    classified[track_id] = (make_model, car_conf)
                else:
                    make_model, car_conf = classified[track_id]

                # Metadata as JSON
                metadata = json.dumps({
                    'vehicle_results': vehicle_results[0].tojson() if vehicle_results else [],
                    'plate_results': plate_results[0].tojson() if plate_results else [],
                    'device': device
                })

                # Insert to DB (error handling for DB lock)
                try:
                    c.execute("""INSERT INTO detections
                                 (timestamp, plate_text, plate_conf, car_make_model, car_conf, track_id,
                                  full_frame_path, plate_crop_path, car_crop_path, metadata)
                                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                              (timestamp, current['text'], current['conf'], make_model, car_conf, track_id,
                               full_path, plate_path, car_path, metadata))
                    conn.commit()
                except sqlite3.Error as e:
                    print(f"DB Error: {e}")

                saved.add(track_id)

    # Classify cars (once per track) and overlay
    for car in car_detections:
        track_id = car['track_id']
        x1, y1 = car['box'][0], car['box'][1]
        if track_id not in classified:
            cx1, cy1, cx2, cy2 = car['box']
            car_crop = frame[cy1:cy2, cx1:cx2]
            make_model, conf = classify_car(car_crop)
            classified[track_id] = (make_model, conf)
        else:
            make_model, conf = classified[track_id]
        # Overlay make/model
        cv2.putText(frame, f'{make_model} ({conf:.2f})', (x1, y1 + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        # Overlay SAVED if applicable
        if track_id in saved:
            cv2.putText(frame, 'SAVED', (x1, y1 + 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    # Display frame
    cv2.imshow('ANPR System', frame)

    # Quit on 'Q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
conn.close()
print("ANPR System stopped.")
