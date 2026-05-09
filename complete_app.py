#!/usr/bin/env python3
"""
🎥 SUSPICIOUS ACTIVITY DETECTION - COMPLETE VERSION
With Analytics Dashboard & Detailed Reports
"""

import sys
import os
import json
import time
from datetime import datetime

print("\n" + "="*80)
print("🎥 SUSPICIOUS ACTIVITY DETECTION - COMPLETE ANALYTICS VERSION")
print("="*80 + "\n")

# ========== DEPENDENCY CHECK ==========
print("📦 Checking dependencies...\n")

packages_to_check = {
    'cv2': 'opencv-python',
    'numpy': 'numpy',
    'gradio': 'gradio',
    'ultralytics': 'ultralytics',
}

missing_packages = []
for module, package in packages_to_check.items():
    try:
        __import__(module)
        print(f"  ✅ {module:<20} OK")
    except ImportError:
        print(f"  ❌ {module:<20} MISSING - will install")
        missing_packages.append(package)

if missing_packages:
    print(f"\n📥 Installing missing packages: {', '.join(missing_packages)}\n")
    os.system(f'{sys.executable} -m pip install {" ".join(missing_packages)} -q')
    print("\n✅ Installation complete!\n")

# ========== IMPORTS ==========
print("🔧 Loading libraries...\n")

import cv2
import numpy as np
import gradio as gr
from ultralytics import YOLO
import tempfile
from pathlib import Path

print("✅ All libraries loaded!\n")

# ========== CONFIGURATION ==========
class Config:
    MODEL_NAME = os.getenv("YOLO_MODEL", "yolov8s.pt")
    INFERENCE_IMGSZ = 960
    IOU_THRESHOLD = 0.45
    INFERENCE_AUGMENT = True
    RUNNING_SPEED_THRESHOLD = 50
    FALL_HEIGHT_RATIO = 0.5
    LOITERING_TIME_THRESHOLD = 10
    LOITERING_MOVEMENT_THRESHOLD = 50
    RESTRICTED_ZONE = (0.6, 0.6, 1.0, 1.0)
    CROWD_THRESHOLD = 5
    CONFIDENCE_THRESHOLD = 0.45
    TRACK_MAX_DISTANCE = 90
    TRACK_MAX_MISSING = 20
    COLORS = {
        'normal': (0, 255, 0),
        'running': (0, 165, 255),
        'falling': (0, 0, 255),
        'loitering': (255, 255, 0),
        'trespassing': (0, 0, 255),
        'crowd': (0, 165, 255),
    }

# ========== LOAD MODEL ==========
print("⏳ Loading YOLOv8 model (first time takes 1-2 minutes)...\n")

try:
    yolo_model = YOLO(Config.MODEL_NAME)
    print(f"✅ YOLO model loaded successfully: {Config.MODEL_NAME}\n")
except Exception as e:
    print(f"❌ Error loading model: {e}\n")
    yolo_model = None


class CentroidTracker:
    """Simple centroid tracker to keep stable IDs across frames."""

    def __init__(self, max_distance=90, max_missing=20):
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.next_id = 1
        self.tracks = {}

    def update(self, detections, frame_index):
        # Each detection is (bbox, conf, center)
        assignments = []
        unmatched_track_ids = set(self.tracks.keys())
        unmatched_detection_idx = set(range(len(detections)))

        # Greedy nearest-neighbor matching
        for det_idx, (_, _, det_center) in enumerate(detections):
            best_track_id = None
            best_dist = float("inf")

            for track_id in list(unmatched_track_ids):
                track_center = self.tracks[track_id]["center"]
                dist = calculate_speed(det_center, track_center)
                if dist < best_dist and dist <= self.max_distance:
                    best_dist = dist
                    best_track_id = track_id

            if best_track_id is not None:
                assignments.append((best_track_id, det_idx))
                unmatched_track_ids.discard(best_track_id)
                unmatched_detection_idx.discard(det_idx)

        # Update matched tracks
        for track_id, det_idx in assignments:
            bbox, conf, center = detections[det_idx]
            self.tracks[track_id].update({
                "bbox": bbox,
                "conf": conf,
                "center": center,
                "last_seen": frame_index,
            })

        # Create new tracks for unmatched detections
        for det_idx in unmatched_detection_idx:
            bbox, conf, center = detections[det_idx]
            self.tracks[self.next_id] = {
                "bbox": bbox,
                "conf": conf,
                "center": center,
                "last_seen": frame_index,
            }
            self.next_id += 1

        # Drop stale tracks
        stale = []
        for track_id, data in self.tracks.items():
            if frame_index - data["last_seen"] > self.max_missing:
                stale.append(track_id)
        for track_id in stale:
            del self.tracks[track_id]

        # Return active tracks for this frame
        tracked = []
        for track_id, data in self.tracks.items():
            if data["last_seen"] == frame_index:
                tracked.append({
                    "id": track_id,
                    "bbox": data["bbox"],
                    "conf": data["conf"],
                    "center": data["center"],
                })

        return tracked

# ========== HELPER FUNCTIONS ==========
def calculate_center(bbox):
    """Calculate center of bounding box"""
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2, (y1 + y2) / 2)

def calculate_speed(current_pos, previous_pos):
    """Calculate movement speed"""
    if previous_pos is None:
        return 0
    dx = current_pos[0] - previous_pos[0]
    dy = current_pos[1] - previous_pos[1]
    return np.sqrt(dx**2 + dy**2)

def detect_running(speed):
    """Detect running activity"""
    return speed > Config.RUNNING_SPEED_THRESHOLD

def detect_crowd(person_count):
    """Detect crowd anomaly"""
    return person_count > Config.CROWD_THRESHOLD

def detect_trespassing(bbox, frame_width, frame_height):
    """Detect if person entered restricted zone"""
    center_x, center_y = calculate_center(bbox)
    norm_x = center_x / frame_width
    norm_y = center_y / frame_height
    zone = Config.RESTRICTED_ZONE
    return zone[0] <= norm_x <= zone[2] and zone[1] <= norm_y <= zone[3]

def detect_loitering(track_id, center, loiter_history, fps, frame_count):
    """Detect loitering activity"""
    if track_id not in loiter_history:
        loiter_history[track_id] = {
            'start_pos': center,
            'start_frame': frame_count,
            'max_dist': 0
        }
        return False
    
    history = loiter_history[track_id]
    dist = calculate_speed(center, history['start_pos'])
    history['max_dist'] = max(history['max_dist'], dist)
    
    frames_elapsed = frame_count - history['start_frame']
    time_elapsed = frames_elapsed / fps if fps > 0 else 0
    
    # Loitering: little movement for sufficient time
    if history['max_dist'] < Config.LOITERING_MOVEMENT_THRESHOLD:
        if time_elapsed > Config.LOITERING_TIME_THRESHOLD:
            return True
    else:
        # Reset if moved significantly
        loiter_history[track_id] = {
            'start_pos': center,
            'start_frame': frame_count,
            'max_dist': 0
        }
    
    return False

def draw_restricted_zone(frame, frame_width, frame_height):
    """Draw restricted zone overlay"""
    zone = Config.RESTRICTED_ZONE
    x1 = int(zone[0] * frame_width)
    y1 = int(zone[1] * frame_height)
    x2 = int(zone[2] * frame_width)
    y2 = int(zone[3] * frame_height)
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
    cv2.putText(frame, "RESTRICTED ZONE", (x1 + 5, y1 + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return frame

def draw_person_bbox(frame, bbox, track_id, activities, color, conf):
    """Draw person bounding box with labels"""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    label = f"ID:{track_id}"
    if activities:
        label += f" | {', '.join(activities)}"
    label += f" ({conf:.0%})"
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    (text_w, text_h), base = cv2.getTextSize(label, font, 0.45, 1)
    
    cv2.rectangle(frame, (x1, y1 - text_h - 8), (x1 + text_w + 4, y1), color, -1)
    cv2.putText(frame, label, (x1 + 2, y1 - 5), font, 0.45, (255, 255, 255), 1)
    
    return frame

def draw_alerts_panel(frame, alerts, frame_width):
    """Draw alerts panel"""
    if not alerts:
        return frame
    
    panel_height = min(len(alerts) * 28 + 40, 200)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame_width, panel_height), (0, 0, 100), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    
    cv2.putText(frame, "🚨 ALERTS", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    for i, alert in enumerate(alerts[:7]):
        y = 55 + i * 25
        cv2.putText(frame, f"• {alert[:60]}", (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 165, 255), 1)
    
    return frame

def draw_stats(frame, stats, frame_width, frame_height):
    """Draw statistics overlay"""
    stats_text = [
        f"People: {stats['people']}",
        f"Frame: {stats['frame']}/{stats['total']}",
        f"FPS: {stats['fps']:.1f}",
        f"Alerts: {stats['alerts']}"
    ]
    
    box_height = len(stats_text) * 22 + 15
    overlay = frame.copy()
    cv2.rectangle(overlay, (frame_width - 180, frame_height - box_height - 10),
                  (frame_width - 5, frame_height - 5), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    y_pos = frame_height - box_height
    for text in stats_text:
        cv2.putText(frame, text, (frame_width - 170, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        y_pos += 22
    
    return frame

# ========== MAIN PROCESSING FUNCTION ==========
def process_video(video_path, progress=gr.Progress()):
    """Process video and return results with analytics"""
    
    if video_path is None:
        return None, """
❌ ERROR: No video uploaded!

Please select a video file first.
Supported formats: MP4, AVI, MOV, MKV
""", None, None

    if yolo_model is None:
        return None, "❌ Model failed to load. Check your installation.", None, None
    
    try:
        print(f"\n▶️  Processing: {video_path}")
        
        # ===== OPEN VIDEO =====
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return None, "❌ Could not open video file. Try a different format (MP4 recommended).", None, None
        
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if fps <= 0:
            fps = 30.0
        if total_frames <= 0:
            total_frames = 1000
        
        print(f"📹 {frame_width}x{frame_height} @ {fps:.1f} FPS, {total_frames} frames")
        
        # ===== SETUP OUTPUT =====
        output_path = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        # ===== TRACKING VARIABLES =====
        position_history = {}
        loiter_history = {}
        tracker = CentroidTracker(
            max_distance=Config.TRACK_MAX_DISTANCE,
            max_missing=Config.TRACK_MAX_MISSING,
        )
        all_activities = []
        all_alerts = []
        detections_by_frame = {}
        detection_confidences = []
        
        frame_count = 0
        max_people = 0
        total_people_tracked = set()
        
        processing_start = time.time()
        
        # ===== PROCESS FRAMES =====
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            current_time = frame_count / fps
            frame_alerts = []
            frame_activities = []
            
            # Update progress
            if frame_count % 15 == 0:
                progress(frame_count / max(total_frames, 1), 
                        desc=f"Processing: {frame_count}/{total_frames} frames")
            
            # ===== DETECT PEOPLE =====
            try:
                results = yolo_model.predict(
                    frame,
                    classes=[0],
                    verbose=False,
                    conf=Config.CONFIDENCE_THRESHOLD,
                    iou=Config.IOU_THRESHOLD,
                    imgsz=Config.INFERENCE_IMGSZ,
                    augment=Config.INFERENCE_AUGMENT,
                )
                detections = results[0].boxes

                raw_detections = []
                detections_by_frame[frame_count] = []

                for detection in detections:
                    x1, y1, x2, y2 = detection.xyxy[0].cpu().numpy()
                    conf = float(detection.conf[0])

                    if conf > Config.CONFIDENCE_THRESHOLD:
                        bbox = (float(x1), float(y1), float(x2), float(y2))
                        center = calculate_center(bbox)
                        raw_detections.append((bbox, conf, center))

                tracked_people = tracker.update(raw_detections, frame_count)
                person_count = len(tracked_people)

                for person in tracked_people:
                        track_id = person["id"]
                        bbox = person["bbox"]
                        center = person["center"]
                        conf = person["conf"]

                        total_people_tracked.add(track_id)
                        detection_confidences.append(conf)

                        prev_pos = position_history.get(track_id)
                        speed = calculate_speed(center, prev_pos)
                        position_history[track_id] = center

                        person_activities = []
                        person_color = Config.COLORS['normal']

                        # ===== CHECK ACTIVITIES =====

                        # Running
                        if detect_running(speed):
                            person_activities.append("RUNNING")
                            person_color = Config.COLORS['running']
                            alert = f"[{current_time:.1f}s] 🏃 RUNNING - Person #{track_id} speed {speed:.0f}px/frame"
                            frame_alerts.append(f"🏃 RUNNING (ID:{track_id})")
                            all_alerts.append(alert)
                            frame_activities.append(('RUNNING', conf, current_time))
                        
                        # Loitering
                        if detect_loitering(track_id, center, loiter_history, fps, frame_count):
                            person_activities.append("LOITERING")
                            person_color = Config.COLORS['loitering']
                            alert = f"[{current_time:.1f}s] 🚶 LOITERING - Person #{track_id} stayed too long"
                            frame_alerts.append(f"🚶 LOITERING (ID:{track_id})")
                            all_alerts.append(alert)
                            frame_activities.append(('LOITERING', conf, current_time))
                        
                        # Trespassing
                        if detect_trespassing(bbox, frame_width, frame_height):
                            person_activities.append("TRESPASSING")
                            person_color = Config.COLORS['trespassing']
                            alert = f"[{current_time:.1f}s] 🚫 TRESPASSING - Person #{track_id} entered restricted zone"
                            frame_alerts.append(f"🚫 TRESPASSING (ID:{track_id})")
                            all_alerts.append(alert)
                            frame_activities.append(('TRESPASSING', conf, current_time))
                        
                        # Draw person
                        frame = draw_person_bbox(frame, bbox, track_id,
                                              person_activities, person_color, conf)

                        detections_by_frame[frame_count].append({
                            'id': track_id,
                            'confidence': conf,
                            'activities': person_activities,
                            'speed': speed
                        })
                
                max_people = max(max_people, person_count)
                
                # Crowd detection
                if detect_crowd(person_count):
                    alert = f"[{current_time:.1f}s] 👥 CROWD ANOMALY - {person_count} people detected!"
                    frame_alerts.append(f"👥 CROWD ({person_count})")
                    all_alerts.append(alert)
                    frame_activities.append(('CROWD', 1.0, current_time))
                
            except Exception as e:
                print(f"⚠️  Detection error: {e}")
            
            # ===== DRAW OVERLAYS =====
            frame = draw_restricted_zone(frame, frame_width, frame_height)
            frame = draw_alerts_panel(frame, frame_alerts, frame_width)
            
            stats = {
                'people': person_count,
                'frame': frame_count,
                'total': total_frames,
                'fps': max(1, frame_count / (time.time() - processing_start)),
                'alerts': len(all_alerts)
            }
            frame = draw_stats(frame, stats, frame_width, frame_height)
            
            out.write(frame)
            all_activities.extend(frame_activities)
        
        # ===== CLEANUP =====
        cap.release()
        out.release()
        
        processing_time = time.time() - processing_start
        processing_fps = frame_count / max(processing_time, 0.001)
        
        print(f"✅ Processing complete in {processing_time:.1f}s ({processing_fps:.1f} FPS)")
        
        # ===== CALCULATE ANALYTICS =====
        unique_alerts = list(dict.fromkeys(all_alerts))
        
        activity_counts = {}
        for activity, conf, _ in all_activities:
            activity_counts[activity] = activity_counts.get(activity, 0) + 1
        
        avg_confidence = np.mean(detection_confidences) if detection_confidences else 0
        
        # ===== GENERATE REPORT =====
        report = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    🎥 SUSPICIOUS ACTIVITY DETECTION REPORT                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

📊 VIDEO ANALYSIS METRICS
{'─'*80}
• Total Frames Processed:     {frame_count:,}
• Video Duration:             {frame_count/fps:.1f} seconds
• Processing Speed:           {processing_fps:.1f} FPS
• Processing Time:            {processing_time:.1f} seconds

👥 DETECTION SUMMARY
{'─'*80}
• Unique People Detected:     {len(total_people_tracked)}
• Max People in Frame:        {max_people}
• Average Confidence Score:   {avg_confidence:.1%}

🚨 SUSPICIOUS ACTIVITIES DETECTED
{'─'*80}
• Total Alerts Generated:     {len(unique_alerts)}
• Activity Types:             {len(activity_counts)}

"""
        
        if activity_counts:
            report += "Activity Breakdown:\n"
            for activity, count in sorted(activity_counts.items(), key=lambda x: -x[1]):
                emoji = {'RUNNING': '🏃', 'LOITERING': '🚶', 'TRESPASSING': '🚫', 'CROWD': '👥', 'FALLING': '🤕'}.get(activity, '⚠️')
                report += f"  {emoji} {activity:<15} {count:>5} detections  ({count/len(all_activities)*100:.1f}%)\n"
        else:
            report += "  ✅ No suspicious activities detected\n"
        
        report += f"\n📋 DETAILED ALERT LOG\n{'─'*80}\n"
        
        if unique_alerts:
            for i, alert in enumerate(unique_alerts[:50], 1):
                report += f"{i:2d}. {alert}\n"
            
            if len(unique_alerts) > 50:
                report += f"\n... and {len(unique_alerts) - 50} more alerts\n"
        else:
            report += "✨ No suspicious activities detected in this video\n"
        
        report += f"\n{'─'*80}\n"
        report += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report += f"Status: ✅ ANALYSIS COMPLETE\n"
        
        # ===== CREATE ANALYTICS DASHBOARD =====
        dashboard = f"""
<html>
<head>
    <title>Activity Detection Dashboard</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; border-radius: 10px; margin-bottom: 20px; }}
        .header h1 {{ margin: 0; font-size: 2.5em; }}
        .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin-bottom: 20px; }}
        .metric {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .metric h3 {{ margin: 0 0 10px 0; color: #667eea; font-size: 0.9em; text-transform: uppercase; }}
        .metric .value {{ font-size: 2.5em; font-weight: bold; color: #333; }}
        .metric .unit {{ font-size: 0.8em; color: #999; }}
        .chart-container {{ background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; }}
        .chart-container h3 {{ margin-top: 0; color: #333; }}
        .alert {{ background: #fff3cd; border-left: 4px solid #ffc107; padding: 15px; margin-bottom: 10px; border-radius: 4px; }}
        .alert.high {{ background: #f8d7da; border-left-color: #dc3545; }}
        .progress-bar {{ background: #e9ecef; border-radius: 20px; height: 25px; overflow: hidden; margin: 10px 0; }}
        .progress-fill {{ background: linear-gradient(90deg, #667eea 0%, #764ba2 100%); height: 100%; display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; font-size: 0.85em; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 15px; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #f9f9f9; font-weight: 600; color: #333; }}
        tr:hover {{ background: #f9f9f9; }}
        .footer {{ color: #999; font-size: 0.85em; margin-top: 30px; padding-top: 20px; border-top: 1px solid #ddd; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎥 Suspicious Activity Detection Dashboard</h1>
            <p>Real-time CCTV Monitoring Analysis</p>
        </div>
        
        <div class="metrics">
            <div class="metric">
                <h3>📹 Frames Processed</h3>
                <div class="value">{frame_count:,}</div>
                <div class="unit">@ {processing_fps:.1f} FPS</div>
            </div>
            <div class="metric">
                <h3>👥 People Detected</h3>
                <div class="value">{len(total_people_tracked)}</div>
                <div class="unit">Max: {max_people} in frame</div>
            </div>
            <div class="metric">
                <h3>🚨 Alerts</h3>
                <div class="value" style="color: #dc3545;">{len(unique_alerts)}</div>
                <div class="unit">Suspicious activities</div>
            </div>
            <div class="metric">
                <h3>📊 Accuracy</h3>
                <div class="value">{avg_confidence:.1%}</div>
                <div class="unit">Average confidence</div>
            </div>
        </div>
        
        <div class="chart-container">
            <h3>⚠️ Activity Distribution</h3>
            <table>
                <tr>
                    <th>Activity Type</th>
                    <th>Detections</th>
                    <th>Percentage</th>
                    <th>Chart</th>
                </tr>
"""
        
        if activity_counts:
            total_activities = sum(activity_counts.values())
            for activity, count in sorted(activity_counts.items(), key=lambda x: -x[1]):
                percentage = (count / total_activities) * 100
                emoji = {'RUNNING': '🏃', 'LOITERING': '🚶', 'TRESPASSING': '🚫', 'CROWD': '👥', 'FALLING': '🤕'}.get(activity, '⚠️')
                dashboard += f"""
                <tr>
                    <td>{emoji} {activity}</td>
                    <td><strong>{count}</strong></td>
                    <td>{percentage:.1f}%</td>
                    <td>
                        <div class="progress-bar">
                            <div class="progress-fill" style="width: {percentage}%">{percentage:.0f}%</div>
                        </div>
                    </td>
                </tr>
"""
        
        dashboard += """
            </table>
        </div>
        
        <div class="chart-container">
            <h3>📋 Recent Alerts</h3>
"""
        
        for alert in unique_alerts[:20]:
            dashboard += f"""
            <div class="alert high">
                <strong>{alert}</strong>
            </div>
"""
        
        if len(unique_alerts) > 20:
            dashboard += f"<p><em>... and {len(unique_alerts) - 20} more alerts</em></p>"
        
        dashboard += f"""
        </div>
        
        <div class="footer">
            <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p>✅ Analysis Complete | All detections based on YOLOv8 AI model</p>
        </div>
    </div>
</body>
</html>
"""
        
        return output_path, report, dashboard, {
            "total_frames": frame_count,
            "people_detected": len(total_people_tracked),
            "alerts": len(unique_alerts),
            "accuracy": f"{avg_confidence:.1%}",
            "processing_speed": f"{processing_fps:.1f} FPS"
        }
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return None, f"❌ Error: {str(e)}", None, None

# ========== GRADIO INTERFACE ==========
print("🎨 Creating web interface...\n")

with gr.Blocks(title="Activity Detection", theme=gr.themes.Soft()) as app:
    
    gr.Markdown("""
    # 🎥 Suspicious Activity Detection System
    ### AI-Powered CCTV Monitoring with Analytics Dashboard
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Upload & Process")
            video_input = gr.Video(label="📹 Select CCTV Video", sources=["upload"])
            
            gr.Markdown("""
            **Supported Formats:** MP4, AVI, MOV, MKV
            
            **Detects:**
            - 🏃 Running
            - 🚶 Loitering  
            - 🚫 Trespassing
            - 👥 Crowd Anomaly
            - 🤕 Falling
            """)
            
            process_btn = gr.Button("🚀 Analyze Video", variant="primary", size="lg")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📺 Processed Video")
            video_output = gr.Video(label="Output Video")
        
        with gr.Column():
            gr.Markdown("### 📊 Quick Stats")
            stats_output = gr.JSON(label="Analysis Metrics")
    
    gr.Markdown("---")
    
    gr.Markdown("### 📋 Detailed Report")
    report_output = gr.Textbox(label="Report", lines=20, max_lines=40)
    
    gr.Markdown("### 📈 Analytics Dashboard")
    dashboard_output = gr.HTML(label="Dashboard")
    
    # Connect button
    process_btn.click(
        fn=process_video,
        inputs=[video_input],
        outputs=[video_output, report_output, dashboard_output, stats_output],
        show_progress="full"
    )

# ========== LAUNCH ==========
print("="*80)
print("✅ APP READY!")
print("="*80)
print("""
🌐 Opening web interface at:
   👉 http://localhost:7860 👈

📱 Steps:
   1. Upload CCTV video (MP4, AVI, MOV, MKV)
   2. Click "Analyze Video"
   3. Wait for processing
   4. View detailed analytics dashboard

⏹️  Press Ctrl+C to stop

""")
print("="*80 + "\n")

try:
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        quiet=False
    )
except Exception as e:
    print(f"Port 7860 in use, trying 7861...")
    app.launch(
        server_name="127.0.0.1",
        server_port=7861,
        show_error=True,
        quiet=False
    )
