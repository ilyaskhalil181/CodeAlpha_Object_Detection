# Real-Time AI Object Detection and Tracking 👁️🤖

An advanced Computer Vision application developed during my Artificial Intelligence Internship at CodeAlpha. The project utilizes a deep learning neural network to isolate, identify, and continuously track targeted everyday objects in real time via a live webcam feed.

## 🚀 Key Features
* **State-of-the-Art Detection:** Integrates the pre-trained **YOLOv8 Medium (`yolov8m.pt`)** deep learning model for high-accuracy object classification.
* **Persistent Object Tracking:** Employs real-time tracking frame vectors to maintain steady tracking IDs across consecutive video frames.
* **Class Isolation Filters:** Features a customized backend filter that ignores human backgrounds ("person" noise), forcing the network to zero in strictly on high-priority objects held in front of the lens.
* **Optimized Confidence Barriers:** Sets precise confidence thresholds (`conf=0.55`) and overlap rules (`iou=0.3`) to entirely eliminate false-positive flickering.

## 🛠️ Tech Stack
* Python
* Ultralytics YOLOv8 Framework
* OpenCV (Open Source Computer Vision Library)

## 📦 Getting Started
1. Install dependencies:
   ```bash
   pip install -r requirements.txt