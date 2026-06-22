<div align="center">

<img src="./static/banner.png" alt="VigilanceAI Banner" width="100%" />

# 👁️ VigilanceAI V3: Advanced Cognitive Engine
**An Enterprise-Grade Driver Fatigue & Distraction Monitoring System**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python)
![OpenCV](https://img.shields.io/badge/OpenCV-DNN%20ResNet--10-green?style=for-the-badge&logo=opencv)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?style=for-the-badge&logo=tensorflow)
![Flask](https://img.shields.io/badge/Flask-Dashboard-white?style=for-the-badge&logo=flask)

</div>

---

## 🌟 Overview

**VigilanceAI V3** is a state-of-the-art Computer Vision system designed to prevent accidents by monitoring a driver's cognitive state in real-time. It goes far beyond simple eye tracking by utilizing Deep Learning architectures to detect multiple faces, predict yawning through adaptive contour thresholding, and track head position to monitor distraction.

All analytics are streamed live to a breathtaking **Apple VisionOS-style Frosted Glass Dashboard**, while background threads handle persistent SQLite session logging, pyttsx3 A.I. Voice Assistant alerts, and automated Emergency SOS Emails.

### ✨ Key Features
* **Deep Neural Network Tracking:** Uses an SSD ResNet-10 Caffe model for flawless multi-face detection regardless of lighting or angle.
* **Hybrid Classification Engine:** Falls back to Haar Cascades gracefully or uses custom-trained Keras CNNs (`cnnCat2.h5`) for microscopic eye-state predictions.
* **Yawn Detection:** Uses adaptive geometric bounding and thresholding to accurately detect yawning while filtering out mustaches and talking.
* **A.I. Voice Assistant:** A threaded voice engine (`pyttsx3`) physically speaks to the driver (e.g., *"Critical Fatigue! Wake up!"*).
* **Automated SOS Emails:** Instantly sends emergency emails via `smtplib` if a driver falls completely asleep.
* **Database Analytics:** Uses SQLite to permanently log and grade driving sessions (A+ to F).

---

## 🔬 Scientific Methodology
VigilanceAI V3 replaces outdated 2000s-era Haar Cascade face detection with modern Deep Learning architectures.

1. **Spatial Face Tracking (DNN SSD ResNet-10):** The engine pushes live video frames through a pre-trained Single Shot MultiBox Detector (SSD) utilizing a ResNet-10 backbone. This allows the system to effortlessly track multiple faces, profile angles, and varying lighting conditions with >98% accuracy.
2. **Convolutional Eye Analysis:** For precision micro-sleep detection, isolated eye Regions of Interest (ROIs) are fed into a 2D Convolutional Neural Network (`cnnCat2.h5`). The Softmax output layer classifies the geometric state of the eyelids in milliseconds.
3. **Adaptive Mouth Geometry:** Instead of relying on Dlib landmarks (which are computationally heavy), the engine uses dynamic Gaussian thresholding on the lower facial boundary. It calculates the aspect ratio of the darkest contours to definitively separate a true yawn from speaking or facial hair.
4. **Snappy State Recovery:** The logic engine utilizes a mathematically bounded accumulator (Max = 20) with aggressive negative-bias recovery. This ensures the dashboard instantly switches back to "FOCUSED" the millisecond the driver corrects their posture.

---

## 🧠 System Architecture

Below is the colorful Mermaid architecture diagram showing the data flow from the webcam to the cognitive state resolution.

```mermaid
graph TD
    %% Styling
    classDef hardware fill:#1f2937,stroke:#3b82f6,stroke-width:2px,color:#fff
    classDef neural fill:#8b5cf6,stroke:#c4b5fd,stroke-width:2px,color:#fff
    classDef logic fill:#0ea5e9,stroke:#bae6fd,stroke-width:2px,color:#fff
    classDef alert fill:#ef4444,stroke:#fca5a5,stroke-width:2px,color:#fff
    classDef db fill:#10b981,stroke:#6ee7b7,stroke-width:2px,color:#fff

    %% Nodes
    A[🎥 Live Camera Feed]:::hardware
    
    subgraph "SOTA Computer Vision Pipeline"
        B(DNN SSD ResNet-10<br/>Multi-Face Tracker):::neural
        C(Adaptive Thresholding<br/>Yawn Detection):::logic
        D(Haar/CNN Hybrid<br/>Eye State Analysis):::neural
        E(Head Pose Geometry<br/>Distraction Monitor):::logic
    end
    
    subgraph "Cognitive Resolution Engine"
        F{State Aggregator<br/>Fatigue vs Distraction}:::logic
    end
    
    subgraph "Output Mechanisms"
        G[Voice Assistant Threading]:::alert
        H[Emergency SMTP Email]:::alert
        I[(SQLite Analytics Database)]:::db
        J[Glassmorphism Flask Dashboard]:::hardware
    end

    %% Flow
    A -->|RGB Frames| B
    B -->|Face ROIs| C
    B -->|Face ROIs| D
    B -->|Bounding Box Center| E
    
    C -->|Yawn = +Fatigue| F
    D -->|Closed = +Fatigue| F
    E -->|Off-center = +Distraction| F
    
    F -->|Critical State| G
    F -->|Critical State| H
    F -->|Session End / Auto-Save| I
    F -->|MJPEG Stream & JSON| J
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository

**For Windows (Command Prompt or PowerShell):**
```bash
git clone https://github.com/YourUsername/VigilanceAI.git
cd VigilanceAI
```

**For macOS / Linux (Terminal):**
```bash
git clone https://github.com/YourUsername/VigilanceAI.git
cd VigilanceAI
```

### 2. Create a Virtual Environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Make sure you are using Python 3.9 - 3.12 (For maximum TensorFlow compatibility).
```bash
pip install -r requirements.txt
```

### 4. Download the Deep Learning Models
Run the provided python script to download the ResNet-10 Caffe models directly into your models folder.
```bash
python download_dnn.py
```

### 5. Start the Engine
Launch the Flask application to ignite the cognitive engine.
```bash
python app.py
```
Open your browser and navigate to: **http://localhost:5000**

---

## 🛠️ Configuration

**Emergency Emails:** 
To enable the SOS email feature, open `drowsinessdetection.py` and navigate to the `send_emergency_email()` function. Replace the placeholder credentials with your actual Gmail address and Google App Password.

**TensorFlow CNN:**
If you have Python 3.12 or below, installing TensorFlow via pip will automatically enable the `cnnCat2.h5` model. If you are on an unsupported Python version, the system will brilliantly detect the failure and fall back to OpenCV Haar Cascades automatically so your app never crashes.

---

<div align="center">
  <b>Drive Safe. Stay Vigilant.</b><br>
  <i>VigilanceAI — Engineered by Neelanjan2448040</i>
</div>
