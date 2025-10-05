#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raspberry Pi 5 - Face Detection + Pixelation (DNN SSD)
Author: A.H. Eslahchi (Professional Engineering Style)

Controls:
  q    : quit
  p    : toggle pixelation on/off
  +/-  : increase/decrease pixel block size
  r    : cycle resolution
  f    : toggle drawing rectangles
  l    : toggle last-face ROI mode (pixelate last detected face if no face found)
"""

import time
import cv2
import numpy as np
from picamera2 import Picamera2

# ---------------------- DNN Model ---------------------- #
DNN_PROTO = "deploy.prototxt"
DNN_MODEL = "res10_300x300_ssd_iter_140000.caffemodel"

# ---------------------- Camera Settings ---------------------- #
RESOLUTIONS = [(640, 480), (1280, 720), (1920, 1080)]
res_idx = 0

# ---------------------- Pixelation Settings ---------------------- #
pixelate_enabled = True
pixel_block = 12
draw_rect = False
last_face_mode = False
last_face_coords = None

# ---------------------- Performance ---------------------- #
prev_time = time.time()
fps = 0.0
proc_latency_ms = 0.0

# ---------------------- Load DNN ---------------------- #
dnn_net = cv2.dnn.readNetFromCaffe(DNN_PROTO, DNN_MODEL)
dnn_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
dnn_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
print("[INFO] DNN SSD model loaded successfully.")

# ---------------------- Camera Init ---------------------- #
picam2 = Picamera2()
cfg = picam2.create_preview_configuration({"size": RESOLUTIONS[res_idx]})
picam2.configure(cfg)
picam2.start()
print(f"[INFO] Picamera2 started @ {RESOLUTIONS[res_idx]}")

# ---------------------- Helpers ---------------------- #
def pixelate_face(img, x, y, w, h, blocks):
    """Apply pixelation to a given ROI."""
    if blocks <= 1:
        return img
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    roi = img[y1:y2, x1:x2]
    if roi.size == 0:
        return img
    h_roi, w_roi = roi.shape[:2]
    small_w = max(1, w_roi // blocks)
    small_h = max(1, h_roi // blocks)
    temp = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    pixelated = cv2.resize(temp, (w_roi, h_roi), interpolation=cv2.INTER_NEAREST)
    img[y1:y2, x1:x2] = pixelated
    return img

def set_resolution(idx):
    """Change camera resolution."""
    global picam2
    w, h = RESOLUTIONS[idx]
    picam2.stop()
    cfg = picam2.create_preview_configuration({"size": (w, h)})
    picam2.configure(cfg)
    picam2.start()
    print(f"[INFO] Resolution set to {w}x{h}")

# ---------------------- Main Loop ---------------------- #
win_name = "Pi5 DNN Face Pixelation"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

try:
    while True:
        t0 = time.time()
        frame = picam2.capture_array()
        if frame is None:
            continue

        # Ensure BGR format
        if frame.shape[2] == 4:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        else:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Rotate camera output if needed
        frame_bgr = cv2.rotate(frame_bgr, cv2.ROTATE_180)

        # Convert back to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_RGB2BGR)

        # Prepare blob for DNN
        h_f, w_f = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame_bgr, (300, 300)), 1.0,
                                     (300, 300), (104.0, 177.0, 123.0))
        dnn_net.setInput(blob)
        detections = dnn_net.forward()

        faces = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf > 0.5:
                bx = int(detections[0, 0, i, 3] * w_f)
                by = int(detections[0, 0, i, 4] * h_f)
                bx2 = int(detections[0, 0, i, 5] * w_f)
                by2 = int(detections[0, 0, i, 6] * h_f)
                x, y = max(0, bx), max(0, by)
                w_box = min(w_f - x, bx2 - bx)
                h_box = min(h_f - y, by2 - by)
                faces.append((x, y, w_box, h_box))

        applied_last_roi = False

        # ------------------ Pixelation ------------------ #
        if pixelate_enabled:
            if faces:
                for (x, y, w_box, h_box) in faces:
                    frame_bgr = pixelate_face(frame_bgr, x, y, w_box, h_box, pixel_block)
                last_face_coords = faces[-1]  # keep last detection
            elif last_face_mode and last_face_coords is not None:
                lx, ly, lw, lh = last_face_coords
                frame_bgr = pixelate_face(frame_bgr, lx, ly, lw, lh, pixel_block)
                applied_last_roi = True

        # ------------------ Rectangles ------------------ #
        if draw_rect and faces:
            for (x, y, w_box, h_box) in faces:
                cv2.rectangle(frame_bgr, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)

        # ------------------ Performance ------------------ #
        t1 = time.time()
        proc_latency_ms = (t1 - t0) * 1000.0
        fps = 0.9 * fps + 0.1 * (1.0 / (t1 - prev_time + 1e-9)) if prev_time else 0.0
        prev_time = t1

        # ------------------ Overlay Info ------------------ #
        info_lines = [
            f"Detector: DNN SSD",
            f"Pixelate: {'ON' if pixelate_enabled else 'OFF'} (block={pixel_block})",
            f"Resolution: {RESOLUTIONS[res_idx][0]}x{RESOLUTIONS[res_idx][1]}",
            f"Faces: {len(faces)}",
            f"Last-face mode: {'ON' if last_face_mode else 'OFF'}",
            f"Latency: {proc_latency_ms:.1f} ms",
            f"FPS: {fps:.1f}"
        ]
        y0, dy = 20, 20
        for i, line in enumerate(info_lines):
            cv2.putText(frame_bgr, line, (8, y0 + i * dy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        if applied_last_roi:
            cv2.putText(frame_bgr, "NO FACE - Using Last ROI",
                        (10, frame_bgr.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

        # ------------------ Display ------------------ #
        cv2.imshow(win_name, frame_bgr)
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            if key == ord('q'):
                break
            elif key == ord('p'):
                pixelate_enabled = not pixelate_enabled
            elif key in (ord('+'), ord('=')):
                pixel_block = min(80, pixel_block + 2)
            elif key in (ord('-'), ord('_')):
                pixel_block = max(1, pixel_block - 2)
            elif key == ord('r'):
                res_idx = (res_idx + 1) % len(RESOLUTIONS)
                set_resolution(res_idx)
            elif key == ord('f'):
                draw_rect = not draw_rect
            elif key == ord('l'):
                last_face_mode = not last_face_mode
                print(f"[INFO] Last-face mode: {'ENABLED' if last_face_mode else 'DISABLED'}")

finally:
    picam2.stop()
    cv2.destroyAllWindows()
