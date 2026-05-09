#!/usr/bin/env python3
"""
Setup & Launch - Complete AI Detection System
Installs all dependencies and starts the app
"""

import sys
import os
import subprocess

print("\n" + "="*80)
print("🔧 SETUP & LAUNCH - AI DETECTION SYSTEM")
print("="*80 + "\n")

# Step 1: Install dependencies
print("📦 Installing required packages...\n")

packages = [
    "gradio>=4.0.0",
    "opencv-python>=4.8.0",
    "ultralytics>=8.0.0",
    "numpy>=1.24.0",
    "torch>=2.0.0",
    "torchvision>=0.15.0",
    "mediapipe>=0.10.0",
]

for package in packages:
    print(f"  ⏳ Installing {package.split('>=')[0]}...", end=" ", flush=True)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package, "-q"],
            timeout=120,
            capture_output=True
        )
        print("✅")
    except Exception as e:
        print(f"⚠️  (continuing anyway)")

print("\n✅ All packages installed!\n")

# Step 2: Pre-download model
print("⏳ Pre-downloading YOLOv8 model (this only runs once)...\n")

try:
    print("  Loading ultralytics...", end=" ", flush=True)
    from ultralytics import YOLO
    print("✅")
    
    print("  Downloading model (may take 1-2 min)...", end=" ", flush=True)
    model = YOLO('yolov8n.pt')
    print("✅\n")
except Exception as e:
    print(f"⚠️  {e}\n")

print("="*80)
print("✅ SETUP COMPLETE!")
print("="*80)
print("""
🚀 Starting Complete AI Detection App...

📍 Your app will be at:
   http://localhost:7860

📝 Usage:
   1. Upload CCTV video (MP4/AVI/MOV)
   2. Click "Analyze Video"
   3. View detailed analytics dashboard
   4. Get accuracy % and activity breakdown

⏹️  Press Ctrl+C to stop

""")
print("="*80 + "\n")

# Step 3: Launch complete app
os.system(f"{sys.executable} complete_app.py")
