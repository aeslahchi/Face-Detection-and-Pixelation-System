# Raspberry Pi 5 – Real-Time Face Detection and Pixelation

A real-time **face detection and anonymization system** built with **Python, OpenCV (DNN-SSD)**, and **Picamera2**.  
It detects faces from the Raspberry Pi camera feed and applies **pixelation (mosaic)** for privacy-preserving video processing.

---

## 🚀 Features

- Real-time **face detection** using OpenCV DNN (SSD-ResNet10)
- **Pixelation effect** for privacy protection
- Adjustable **pixel block size**
- Dynamic **resolution switching** (480p / 720p / 1080p)
- Real-time **performance display** (FPS, latency, face ratio)
- Keyboard controls for toggling features

---

## 🧠 Tech Stack

- **Language:** Python 3  
- **Libraries:** OpenCV, NumPy, Picamera2  
- **Hardware:** Raspberry Pi 5 + Camera Module (CSI interface)

---

## ⚙️ Installation

### 1️⃣ Create Virtual Environment
```bash
python3 -m venv faceenv
source faceenv/bin/activate
pip install --upgrade pip
