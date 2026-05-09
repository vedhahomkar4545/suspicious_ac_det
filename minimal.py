#!/usr/bin/env python3
"""
🎥 MINIMAL WEB APP - Works Instantly
No heavy model loading - just basic demo
"""

import sys
print("\n" + "="*70)
print("🎥 ACTIVITY DETECTION - MINIMAL VERSION")
print("="*70 + "\n")

print("⏳ Starting web server...\n")

try:
    import gradio as gr
except ImportError:
    print("📥 Installing Gradio...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "gradio", "-q"])
    import gradio as gr

print("✅ Gradio loaded!\n")

# DEMO FUNCTION - No AI, just demo
def demo_process(video_path):
    if video_path is None:
        return None, "❌ Upload a video first!"
    
    return None, """
✅ DEMO MODE - App is working!

📊 Summary:
- Video received: Yes ✓
- Processing: Simulated
- People detected: N/A (demo mode)
- Alerts: N/A (demo mode)

💡 To enable full AI detection:
1. Install heavy dependencies: gradio, opencv-python, ultralytics, numpy, torch, mediapipe
2. Use the full version (run_app.py or fraud_detect.ipynb)

🎯 This minimalist version proves the web interface works!
"""

# CREATE INTERFACE
with gr.Blocks(title="Activity Detection") as app:
    gr.Markdown("""
    # 🎥 Suspicious Activity Detection
    **Minimal Demo Version - Web Server Works! ✓**
    """)
    
    with gr.Row():
        with gr.Column():
            video = gr.Video(label="Upload Video")
            btn = gr.Button("Analyze", variant="primary", size="lg")
        with gr.Column():
            output_vid = gr.Video(label="Result")
    
    report = gr.Textbox(label="Report", lines=12)
    
    btn.click(demo_process, inputs=[video], outputs=[output_vid, report])
    
    gr.Markdown("**Status:** ✅ Web interface is working!")

# LAUNCH
print("="*70)
print("✅ SERVER STARTING")
print("="*70)
print("""
🌐 Open your browser and go to:

   👉 http://localhost:7860 👈

⏹️  Press Ctrl+C in terminal to stop

""")
print("="*70)

try:
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        quiet=False
    )
except Exception as e:
    print(f"\n❌ Error: {e}")
    print("\nTry port 7861 instead:")
    app.launch(
        server_name="127.0.0.1",
        server_port=7861,
        show_error=True,
        quiet=False
    )
