# Real-Time Face Detection and Pixelation System – Raspberry Pi 5  
**Author:** Amir Hossein Eslahchi  
**Date:** October 2025  

---

## 🧠 Overview
This project implements a **real-time face detection and pixelation system** on the **Raspberry Pi 5** using **Python**, **OpenCV**, and **Picamera2**.  
It detects faces in live camera feeds and automatically applies a pixelation effect to maintain privacy.  
The system uses the **ResNet-10 SSD (Caffe model)** for accurate and efficient face detection.

---

## 🎯 Features
- Real-time face detection on Raspberry Pi 5  
- Automatic pixelation of detected faces  
- Adjustable pixelation intensity  
- Keyboard-based controls (toggle pixelation, change resolution, etc.)  
- Runs entirely on-device (no cloud processing)  
- Works with both CSI and USB cameras  

---

## 🧩 Hardware Requirements
- Raspberry Pi 5 (recommended for performance)  
- Raspberry Pi Camera Module (CSI) or USB webcam  
- HDMI display  
- Keyboard for runtime controls  

---

## 🧰 Software Requirements
- Raspberry Pi OS (Bookworm or later)  
- Python 3.11 or newer  
- Virtual environment (`venv`) recommended  

---

## ⚙️ Installation

### 1. Create and activate virtual environment
```bash
sudo apt update
sudo apt install python3-venv -y
python3 -m venv faceenv
source faceenv/bin/activate
```

### 2. Install required packages
```bash
sudo apt install python3-opencv python3-picamera2 python3-numpy -y
pip install imutils
```

### 3. (Optional) Install extra tools for development
```bash
sudo apt install thonny mu-editor -y
```

---

## 🚀 Run the Program
```bash
python3 face_pixelate.py
```

### Keyboard Controls
| Key | Function |
|-----|-----------|
| **p** | Toggle pixelation ON/OFF |
| **r** | Change resolution |
| **q** | Quit the program |

---

## 🧠 Model Details
- **Model:** `ResNet-10 SSD (res10_300x300_ssd_iter_140000.caffemodel)`  
- **Framework:** Caffe  
- **Configuration:** `deploy.prototxt`  
- **Input Size:** 300×300  
- **Confidence Threshold:** 0.5  

---

## 🖼️ Output Example
The system shows a live feed with pixelated faces in real-time:  
- Detected faces are covered with pixel blocks.  
- Frame rate (FPS) is displayed on screen.  
- Resolution and model info shown in overlay text.

---

## 🧾 License
This project is released under the **MIT License**.  
You are free to use, modify, and distribute it with proper attribution.

---

## 💬 Author
**Amir Hossein Eslahchi**  
Embedded Systems & Computer Vision Engineer  
📧 Contact: [YourEmail@example.com]  
🔗 GitHub: [github.com/YourUsername]
