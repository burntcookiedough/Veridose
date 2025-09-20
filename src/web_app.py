#!/usr/bin/env python3
"""
web_app.py

Beautiful Flask web interface for Veri-Dose.
- Clean Bootstrap-style UI
- Live camera preview for enrollment & authentication
- Shows last dispense result with image
"""

import os, logging, cv2, shutil, subprocess, tempfile, time
from camera_lock import camera_lock
from flask import Flask, request, render_template_string, redirect, url_for, Response
import face_auth, orchestrator

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

last_result = None
last_image = None
camera_index = 0

# ------------------------
# Camera feed generator
# ------------------------
def gen_frames():
    while True:
        with camera_lock:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmpfile:
                temp_path = tmpfile.name
            
            try:
                # Command to capture an image with rpicam-still
                command = [
                    "rpicam-still",
                    "-o", temp_path,
                    "-t", "1",  # Minimal timeout to capture as fast as possible
                    "-n",  # No preview
                    "--width", "640",
                    "--height", "480"
                ]
                
                # Execute the command
                subprocess.run(command, check=True, capture_output=True, text=True)
                
                # Read the captured image
                frame = cv2.imread(temp_path)
                if frame is None:
                    continue

                _, buffer = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

            except Exception as e:
                logging.error(f"Error in gen_frames: {e}")
                # If there's an error, yield a placeholder image or nothing
                pass
            finally:
                # Clean up the temporary file
                if os.path.exists(temp_path):
                    os.remove(temp_path)
        
        # Control the frame rate
        time.sleep(0.1)  # Adjust for desired frame rate

@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ------------------------
# Templates (Bootstrap UI)
# ------------------------
BASE_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Veri-Dose</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
  <style>
    body { background: #f8f9fa; }
    .container { margin-top: 30px; }
    .card { margin-bottom: 20px; }
    .btn { margin: 5px; }
    img { border-radius: 8px; margin-top: 10px; }
  </style>
</head>
<body>
<div class="container">
  <h1 class="mb-4">💊 Veri-Dose: Smart Pill Dispenser</h1>

  <div class="card p-3">
    <a class="btn btn-primary" href="{{ url_for('enroll') }}">➕ Enroll User</a>
    <a class="btn btn-warning" href="{{ url_for('auth') }}">🔑 Authenticate</a>
    <a class="btn btn-success" href="{{ url_for('dispense') }}">🚀 Full Cycle</a>
    <a class="btn btn-secondary" href="{{ url_for('logs') }}">📜 Logs</a>
  </div>

  {% if result %}
  <div class="card p-3">
    <h4>Last Result</h4>
    <pre>{{ result }}</pre>
    {% if image %}
      <img src="{{ url_for('static', filename=image) }}" width="300">
    {% endif %}
  </div>
  {% endif %}
</div>
</body>
</html>
"""

HTML_ENROLL = """
<!DOCTYPE html>
<html>
<head>
  <title>Enroll</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
</head>
<body class="p-4">
  <h2>Enroll User</h2>
  <form method="POST" class="mb-3">
    <input class="form-control mb-2" type="text" name="username" placeholder="Username" required>
    <input class="form-control mb-2" type="text" name="pill" placeholder="Pill Name" required>
    <button class="btn btn-success" type="submit">Enroll via Camera</button>
  </form>
  <h5>Camera Preview</h5>
  <img src="{{ url_for('video_feed') }}" width="400">
  <p><a href="{{ url_for('index') }}">⬅ Back</a></p>
</body>
</html>
"""

HTML_AUTH = """
<!DOCTYPE html>
<html>
<head>
  <title>Authenticate</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
</head>
<body class="p-4">
  <h2>Authentication</h2>
  <p>Look at the camera. System will try to recognize you.</p>
  <img src="{{ url_for('video_feed') }}" width="400">
  <form method="POST" class="mt-3">
    <button class="btn btn-warning" type="submit">Run Authentication</button>
  </form>
  <p><a href="{{ url_for('index') }}">⬅ Back</a></p>
</body>
</html>
"""

# ------------------------
# Routes
# ------------------------
@app.route("/")
def index():
    return render_template_string(BASE_HTML, result=last_result, image=last_image)

@app.route("/enroll", methods=["GET","POST"])
def enroll():
    global last_result
    if request.method=="POST":
        username=request.form["username"]
        pill=request.form["pill"]
        ok=face_auth.enroll(username,pill,camera_index=camera_index)
        last_result=f"Enroll {username} with pill {pill}: {'OK' if ok else 'FAIL'}"
        return redirect(url_for("index"))
    return render_template_string(HTML_ENROLL)

@app.route("/auth", methods=["GET","POST"])
def auth():
    global last_result
    if request.method=="POST":
        matched,user,pill,score=face_auth.authenticate(timeout=10)
        if matched:
            last_result=f"Auth OK: {user}, pill={pill}, score={score:.2f}"
        else:
            last_result="Auth FAIL"
        return redirect(url_for("index"))
    return render_template_string(HTML_AUTH)

@app.route("/dispense")
def dispense():
    global last_result,last_image
    res=orchestrator.run_cycle(timeout=10)
    last_result=str(res)
    if res.get("image") and os.path.exists(res["image"]):
        os.makedirs("static",exist_ok=True)
        static_path=os.path.join("static","last.jpg")
        shutil.copy(res["image"],static_path)
        last_image="last.jpg"
    else:
        last_image=None
    return redirect(url_for("index"))

@app.route("/logs")
def logs():
    try:
        with open("system.log","r") as f: log_text=f.read()
    except: log_text="No logs yet."
    return f"<pre>{log_text}</pre><p><a href='/'>⬅ Back</a></p>"

# ------------------------
# Entry
# ------------------------
if __name__=="__main__":
    file_handler=logging.FileHandler("system.log")
    file_handler.setLevel(logging.INFO)
    logging.getLogger().addHandler(file_handler)
    app.run(host="0.0.0.0", port=5000, debug=False)
