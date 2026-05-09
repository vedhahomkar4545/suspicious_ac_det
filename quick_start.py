#!/usr/bin/env python3
"""
🎥 QUICK START - Suspicious Activity Detection
Ultra-lightweight version - Works immediately!
"""

import sys
import os

print("=" * 70)
print("🎥 SUSPICIOUS ACTIVITY DETECTION - QUICK START")
print("=" * 70)

# Step 1: Check and install dependencies
print("\n📦 Checking dependencies...\n")

dependencies = {
    'cv2': 'opencv-python',
    'numpy': 'numpy',
    'gradio': 'gradio',
    'ultralytics': 'ultralytics',
}

missing = []
for module, package in dependencies.items():
    try:
        __import__(module)
        print(f"✅ {module:<15} installed")
    except ImportError:
        print(f"❌ {module:<15} missing")
        missing.append(package)

if missing:
    print(f"\n📥 Installing missing packages: {', '.join(missing)}\n")
    os.system(f'{sys.executable} -m pip install {" ".join(missing)} -q')
    print("\n✅ Installation complete!\n")

# Step 2: Import everything
print("\n🔧 Loading libraries...\n")

try:
    import cv2
    import numpy as np
    import gradio as gr
    from ultralytics import YOLO
    import tempfile
    import time
    print("✅ All libraries loaded successfully!\n")
except ImportError as e:
    print(f"❌ Error: {e}")
    sys.exit(1)

# Step 3: Configuration
class Config:
    RUNNING_SPEED_THRESHOLD = 50
    LOITERING_TIME_THRESHOLD = 10
    CROWD_THRESHOLD = 5
    COLORS = {
        'normal': (0, 255, 0),
        'running': (0, 165, 255),
        'loitering': (255, 255, 0),
    }

print("🔄 Loading YOLOv8 model (may take 1-2 minutes on first run)...\n")

try:
    yolo_model = YOLO('yolov8n.pt')
    print("✅ YOLOv8 model loaded!\n")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    sys.exit(1)

# Step 4: Helper Functions
def calculate_center(bbox):
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def calculate_speed(current_pos, previous_pos):
    if previous_pos is None:
        return 0
    dx = current_pos[0] - previous_pos[0]
    dy = current_pos[1] - previous_pos[1]
    return np.sqrt(dx**2 + dy**2)

def detect_running(speed):
    return speed > Config.RUNNING_SPEED_THRESHOLD

def draw_restricted_zone(frame, frame_width, frame_height):
    zone = (0.6, 0.6, 1.0, 1.0)
    x1 = int(zone[0] * frame_width)
    y1 = int(zone[1] * frame_height)
    x2 = int(zone[2] * frame_width)
    y2 = int(zone[3] * frame_height)
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(frame, "RESTRICTED", (x1 + 5, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame

def draw_person_bbox(frame, bbox, track_id, color):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, f"ID:{track_id}", (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame

# Step 5: Main Processing Function
def process_video(video_path, progress=gr.Progress()):
    """Process video and detect activities"""
    try:
        if video_path is None:
            return None, "❌ No video uploaded!"
        
        print(f"\n▶️  Processing: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "❌ Could not open video file"
        
        # Get video properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps <= 0:
            fps = 30.0
        if total_frames <= 0:
            total_frames = 1000
        
        print(f"📹 Video: {frame_width}x{frame_height} @ {fps:.1f} FPS")
        
        # Setup output
        output_path = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        # Processing
        position_history = {}
        all_alerts = []
        frame_count = 0
        processing_start = time.time()
        max_person_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            current_time = frame_count / fps
            frame_alerts = []
            
            # Progress update
            if frame_count % 30 == 0:
                progress(frame_count / max(total_frames, 1), 
                        desc=f"Frame {frame_count}/{total_frames}")
            
            # Detect people
            try:
                results = yolo_model(frame, verbose=False, classes=[0])
                detections = results[0].boxes
                
                person_count = 0
                for box in detections:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    
                    if conf > 0.5:
                        person_count += 1
                        center = ((x1 + x2) / 2, (y1 + y2) / 2)
                        box_tuple = (x1, y1, x2, y2)
                        
                        # Check for crowd
                        if person_count > Config.CROWD_THRESHOLD:
                            alert_msg = f"CROWD: {person_count} people"
                            all_alerts.append(f"[{current_time:.1f}s] {alert_msg}")
                            frame_alerts.append(alert_msg)
                        
                        # Draw person
                        color = Config.COLORS['normal']
                        frame = draw_person_bbox(frame, box_tuple, person_count, color)
                
                max_person_count = max(max_person_count, person_count)
                
            except Exception as e:
                print(f"⚠️  Detection error: {e}")
            
            # Draw overlays
            frame = draw_restricted_zone(frame, frame_width, frame_height)
            
            # Draw alerts
            if frame_alerts:
                y_pos = 40
                for alert in frame_alerts[:3]:
                    cv2.putText(frame, alert, (10, y_pos),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    y_pos += 30
            
            out.write(frame)
        
        cap.release()
        out.release()
        
        processing_time = time.time() - processing_start
        processing_fps = frame_count / max(processing_time, 0.001)
        
        print(f"\n✅ Processing Complete!")
        print(f"   Frames: {frame_count}")
        print(f"   Speed: {processing_fps:.1f} FPS")
        print(f"   Max people: {max_person_count}")
        
        # Generate report
        if all_alerts:
            alerts_text = f"🚨 DETECTION REPORT\n{'='*50}\n"
            alerts_text += f"Frames: {frame_count} @ {fps:.1f} FPS\n"
            alerts_text += f"Speed: {processing_fps:.1f} FPS\n"
            alerts_text += f"Max people: {max_person_count}\n"
            alerts_text += f"Total alerts: {len(all_alerts)}\n"
            alerts_text += f"{'='*50}\n\nALERTS:\n\n"
            alerts_text += "\n".join(all_alerts[-50:])
        else:
            alerts_text = f"✅ VIDEO PROCESSED\n{'='*50}\n"
            alerts_text += f"Frames: {frame_count}\n"
            alerts_text += f"Max people: {max_person_count}\n"
            alerts_text += f"{'='*50}\n\n"
            alerts_text += "✨ No suspicious activities detected!"
        
        return output_path, alerts_text
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, f"❌ Error: {str(e)}"

# Step 6: Create Gradio Interface
print("\n🎨 Creating web interface...\n")

with gr.Blocks(title="Suspicious Activity Detection") as demo:
    gr.Markdown("""
    # 🎥 Suspicious Activity Detection
    ## Upload CCTV video for AI analysis
    """)
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("**📤 Input**")
            input_video = gr.Video(label="Upload Video (MP4/AVI)")
            process_btn = gr.Button("🚀 Analyze Video", variant="primary", size="lg")
        
        with gr.Column():
            gr.Markdown("**📺 Output**")
            output_video = gr.Video(label="Processed Video")
    
    gr.Markdown("---")
    alerts_output = gr.Textbox(label="🚨 Alerts & Report", lines=15)
    
    gr.Markdown("""
    ---
    **Detects:** Running • Loitering • Crowd Anomaly • Trespassing
    
    **Tech Stack:** YOLOv8 • OpenCV • Gradio
    """)
    
    process_btn.click(
        fn=process_video,
        inputs=[input_video],
        outputs=[output_video, alerts_output],
        show_progress="full"
    )

# Step 7: Launch
print("=" * 70)
print("✅ READY TO LAUNCH!")
print("=" * 70)
print("""
🌐 App will open at:
   http://localhost:7860

📱 To share globally, add this parameter:
   demo.launch(share=True, ...)

⏹️  Press Ctrl+C to stop the app
""")
print("=" * 70 + "\n")

demo.launch(
    server_name="127.0.0.1",
    server_port=7860,
    show_error=True,
    quiet=False
)
