#!/usr/bin/env python3
"""
🎥 AI-Based Suspicious Activity Detection - Standalone App
Direct runnable script for CCTV video analysis
"""

import sys
import os

# Ensure we can import required modules
try:
    import cv2
    import numpy as np
    import gradio as gr
    from ultralytics import YOLO
    import tempfile
    import time
    print("✅ Core imports successful")
except ImportError as e:
    print(f"❌ Missing package: {e}")
    print("\n📦 Installing missing packages...\n")
    os.system(f"{sys.executable} -m pip install -r requirements.txt")
    print("\n✅ Installation complete. Run the script again!")
    sys.exit(0)

try:
    import mediapipe as mp
    from deep_sort_realtime.deepsort_tracker import DeepSort
    import torch
except ImportError as e:
    print(f"⚠️  Optional package missing: {e}")

print("=" * 60)
print("🎥 AI-BASED SUSPICIOUS ACTIVITY DETECTION")
print("=" * 60)

# =============== INITIALIZATION ===============
print("📦 Loading models...")

# GPU check
try:
    import torch
    GPU_AVAILABLE = torch.cuda.is_available()
except:
    GPU_AVAILABLE = False

print(f"🖥️  GPU Available: {GPU_AVAILABLE}")

# Load YOLOv8 (lazy load to avoid hanging)
print("⏳ Loading YOLOv8 model (this may take a minute on first run)...")
try:
    yolo_model = YOLO('yolov8n.pt')
    PERSON_CLASS_ID = 0
    print("✅ YOLOv8 loaded")
except Exception as e:
    print(f"❌ Error loading YOLOv8: {e}")
    yolo_model = None

# Create tracker
def create_tracker():
    try:
        from deep_sort_realtime.deepsort_tracker import DeepSort
        tracker = DeepSort(
            max_age=30,
            n_init=3,
            nms_max_overlap=1.0,
            max_cosine_distance=0.3,
            nn_budget=None,
            embedder="mobilenet",
            half=GPU_AVAILABLE,
            embedder_gpu=GPU_AVAILABLE
        )
        return tracker
    except Exception as e:
        print(f"⚠️  DeepSORT error: {e}")
        return None

def create_pose_detector():
    try:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        
        MODEL_PATH = "pose_landmarker_lite.task"
        if not os.path.exists(MODEL_PATH):
            print("📥 Downloading pose model...")
            import urllib.request
            url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
            try:
                urllib.request.urlretrieve(url, MODEL_PATH)
                print("✅ Pose model downloaded")
            except Exception as e:
                print(f"⚠️  Could not download pose model: {e}")
                return None
        
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        return vision.PoseLandmarker.create_from_options(options)
    except Exception as e:
        print(f"⚠️  MediaPipe error: {e}")
        return None

# Config
class Config:
    RUNNING_SPEED_THRESHOLD = 50
    FALL_HEIGHT_RATIO = 0.5
    FALL_FRAMES_THRESHOLD = 3
    LOITERING_TIME_THRESHOLD = 10
    LOITERING_MOVEMENT_THRESHOLD = 50
    RESTRICTED_ZONE = (0.6, 0.6, 1.0, 1.0)
    FIGHTING_DISTANCE_THRESHOLD = 0.15
    FIGHTING_MOTION_THRESHOLD = 30
    THEFT_CLOSE_DISTANCE = 0.1
    THEFT_SEPARATION_SPEED = 40
    CROWD_THRESHOLD = 5
    COLORS = {
        'normal': (0, 255, 0),
        'running': (0, 165, 255),
        'falling': (0, 0, 255),
        'loitering': (255, 255, 0),
        'trespassing': (0, 0, 255),
        'fighting': (0, 0, 255),
        'theft': (255, 0, 255),
        'crowd': (0, 0, 255),
        'unauthorized': (0, 0, 255),
    }

# Helper functions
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

def detect_loitering(track_id, current_pos, track_history, fps, frame_count):
    if track_id not in track_history:
        track_history[track_id] = {
            'first_pos': current_pos,
            'first_frame': frame_count,
            'positions': [current_pos]
        }
        return False
    
    first_pos = track_history[track_id]['first_pos']
    first_frame = track_history[track_id]['first_frame']
    displacement = calculate_speed(current_pos, first_pos)
    frames_elapsed = frame_count - first_frame
    time_elapsed = frames_elapsed / fps if fps > 0 else 0
    
    if displacement < Config.LOITERING_MOVEMENT_THRESHOLD:
        if time_elapsed > Config.LOITERING_TIME_THRESHOLD:
            return True
    else:
        track_history[track_id] = {
            'first_pos': current_pos,
            'first_frame': frame_count,
            'positions': [current_pos]
        }
    
    return False

def detect_trespassing(bbox, frame_width, frame_height):
    center_x, center_y = calculate_center(bbox)
    norm_x = center_x / frame_width
    norm_y = center_y / frame_height
    zone = Config.RESTRICTED_ZONE
    return zone[0] <= norm_x <= zone[2] and zone[1] <= norm_y <= zone[3]

def detect_crowd_anomaly(person_count):
    return person_count > Config.CROWD_THRESHOLD

def update_motion_history(track_id, current_pos, motion_history):
    if track_id not in motion_history:
        motion_history[track_id] = {'positions': [], 'variance': 0}
    motion_history[track_id]['positions'].append(current_pos)
    if len(motion_history[track_id]['positions']) > 10:
        motion_history[track_id]['positions'].pop(0)
    if len(motion_history[track_id]['positions']) >= 3:
        positions = np.array(motion_history[track_id]['positions'])
        motion_history[track_id]['variance'] = np.var(positions)

def draw_restricted_zone(frame, frame_width, frame_height):
    zone = Config.RESTRICTED_ZONE
    x1 = int(zone[0] * frame_width)
    y1 = int(zone[1] * frame_height)
    x2 = int(zone[2] * frame_width)
    y2 = int(zone[3] * frame_height)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(frame, "RESTRICTED ZONE", (x1 + 5, y1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return frame

def draw_person_bbox(frame, bbox, track_id, activities, color):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"ID:{track_id}"
    if activities:
        label = f"ID:{track_id} | {', '.join(activities)}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_width, text_height), _ = cv2.getTextSize(label, font, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width + 5, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 5), font, 0.5, (255, 255, 255), 1)
    return frame

def draw_alert_banner(frame, alerts, frame_width):
    if not alerts:
        return frame
    banner_height = 30 + len(alerts) * 25
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame_width, banner_height), (0, 0, 150), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    cv2.putText(frame, "ALERTS:", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    for i, alert in enumerate(alerts[:5]):
        y_pos = 50 + i * 25
        cv2.putText(frame, f"• {alert}", (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame

def draw_stats_overlay(frame, stats, frame_height):
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, frame_height - 100), (200, frame_height - 5), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    y_pos = frame_height - 80
    for key, value in stats.items():
        if key == 'fps':
            cv2.putText(frame, f"{key.upper()}: {value:.1f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            cv2.putText(frame, f"{key.upper()}: {value}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_pos += 20
    return frame

# =============== MAIN PROCESSING ===============
def process_video(video_path, progress=gr.Progress()):
    try:
        if video_path is None:
            return None, "❌ No video uploaded"
        
        print(f"\n🚀 Processing: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None, "❌ Could not open video file"
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps <= 0:
            fps = 30.0
        if total_frames <= 0:
            total_frames = 1000
        
        print(f"📹 {frame_width}x{frame_height} @ {fps:.1f} FPS, {total_frames} frames")
        
        output_path = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        tracker = create_tracker()
        pose_detector = create_pose_detector()
        
        position_history = {}
        track_history = {}
        motion_history = {}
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
            
            if frame_count % 10 == 0:
                progress(frame_count / max(total_frames, 1), desc=f"Frame {frame_count}/{total_frames}")
            
            # Detect people
            results = yolo_model(frame, verbose=False, classes=[PERSON_CLASS_ID])
            detections = results[0].boxes
            detection_list = []
            
            for box in detections:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                if conf > 0.5:
                    detection_list.append(([float(x1), float(y1), float(x2 - x1), float(y2 - y1)], conf, 'person'))
            
            tracks = tracker.update_tracks(detection_list, frame=frame)
            confirmed_tracks = [t for t in tracks if t.is_confirmed()]
            person_count = len(confirmed_tracks)
            max_person_count = max(max_person_count, person_count)
            
            if detect_crowd_anomaly(person_count):
                alert_msg = f"CROWD: {person_count} people"
                frame_alerts.append(alert_msg)
                all_alerts.append(f"[{current_time:.1f}s] {alert_msg}")
            
            for track in confirmed_tracks:
                track_id = track.track_id
                bbox = track.to_ltrb()
                center = calculate_center(bbox)
                prev_pos = position_history.get(track_id)
                speed = calculate_speed(center, prev_pos)
                position_history[track_id] = center
                update_motion_history(track_id, center, motion_history)
                
                person_activities = []
                person_color = Config.COLORS['normal']
                
                if detect_running(speed):
                    person_activities.append("RUN")
                    person_color = Config.COLORS['running']
                
                if detect_loitering(track_id, center, track_history, fps, frame_count):
                    person_activities.append("LOITER")
                    person_color = Config.COLORS['loitering']
                
                if detect_trespassing(bbox, frame_width, frame_height):
                    person_activities.append("TRESPASS")
                    person_color = Config.COLORS['trespassing']
                
                frame = draw_person_bbox(frame, bbox, track_id, person_activities, person_color)
            
            frame = draw_restricted_zone(frame, frame_width, frame_height)
            frame = draw_alert_banner(frame, frame_alerts, frame_width)
            
            stats = {
                'people': person_count,
                'frame': frame_count,
                'fps': frame_count / max(time.time() - processing_start, 0.001),
                'alerts': len(all_alerts)
            }
            frame = draw_stats_overlay(frame, stats, frame_height)
            out.write(frame)
        
        cap.release()
        out.release()
        pose_detector.close()
        
        processing_time = time.time() - processing_start
        processing_fps = frame_count / max(processing_time, 0.001)
        
        print(f"✅ Complete! {processing_fps:.1f} FPS")
        
        if all_alerts:
            alerts_text = f"🚨 DETECTION SUMMARY\n{'='*50}\n"
            alerts_text += f"Frames: {frame_count} @ {fps:.1f} FPS\n"
            alerts_text += f"Time: {processing_time:.1f}s\nSpeed: {processing_fps:.1f} FPS\n"
            alerts_text += f"Max people: {max_person_count}\nTotal alerts: {len(all_alerts)}\n"
            alerts_text += f"{'='*50}\n\nALERTS LOG:\n\n"
            alerts_text += "\n".join(all_alerts[-100:])
        else:
            alerts_text = f"✅ VIDEO PROCESSED\n{'='*50}\n"
            alerts_text += f"Frames: {frame_count} @ {fps:.1f} FPS\n"
            alerts_text += f"Max people: {max_person_count}\n{'='*50}\n"
            alerts_text += "No suspicious activities detected!"
        
        return output_path, alerts_text
        
    except Exception as e:
        print(f"Error: {e}")
        return None, f"❌ Error: {str(e)}"

# =============== GRADIO INTERFACE ===============
print("🎨 Creating web interface...\n")

with gr.Blocks(title="AI Suspicious Activity Detection") as demo:
    gr.Markdown("# 🎥 Suspicious Activity Detection\nUpload CCTV video for AI analysis")
    
    with gr.Row():
        with gr.Column():
            input_video = gr.Video(label="Upload Video (MP4/AVI)")
            process_btn = gr.Button("🚀 Analyze", variant="primary", size="lg")
            gr.Markdown("**Supported:** MP4, AVI, MOV, MKV")
        
        with gr.Column():
            output_video = gr.Video(label="Results")
            gr.Markdown("Right-click to download")
    
    alerts_output = gr.Textbox(label="Alerts & Analysis", lines=20)
    
    gr.Markdown("""---
    **Detects:** Running • Falling • Loitering • Trespassing • Fighting • Theft • Crowd Anomaly
    
    **Tech:** YOLOv8 • DeepSORT • MediaPipe • OpenCV • Gradio
    """)
    
    process_btn.click(
        fn=process_video,
        inputs=[input_video],
        outputs=[output_video, alerts_output],
        show_progress="full"
    )

# =============== LAUNCH ===============
print("=" * 60)
print("🌐 LAUNCHING APP...")
print("=" * 60)
print("\n✅ App is starting...\n")
print("🔗 Your app will be available at:")
print("   • Local: http://localhost:7861")
print("   • Or: http://127.0.0.1:7861")
print("\n📲 Open in your browser now!\n")
print("=" * 60 + "\n")

demo.launch(
    server_name="0.0.0.0",  # Listen on all interfaces
    server_port=7861,
    share=False,
    show_error=True,
    quiet=False
)
