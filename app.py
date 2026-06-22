from flask import Flask, render_template, Response, jsonify
from drowsinessdetection import VigilanceSystem
import cv2
import database

app = Flask(__name__)

# Initialize the Vigilance System globally
vigilance = VigilanceSystem()

@app.route('/')
def index():
    """Renders the breathtaking frontend dashboard."""
    history = database.get_history()
    return render_template('index.html', history=history)

def gen_frames():
    """Generator function that yields JPEG frames from the Vigilance System."""
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Process the frame through our AI system to draw the HUD
        processed_frame = vigilance.process_frame(frame)
        
        # Encode the frame in JPEG format
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame_bytes = buffer.tobytes()
        
        # Yield the frame in byte format for MJPEG streaming
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    """Video streaming route. Put this in the src attribute of an img tag."""
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/metrics')
def metrics():
    """Returns the current state of the AI engine as JSON for reporting."""
    focus_time_secs = vigilance.focused_frames / 15.0 # Approx 15 FPS
    
    # Save session logic (auto-save every 1 minute of focus time to simulate persistence)
    if vigilance.focused_frames > 0 and vigilance.focused_frames % 900 == 0: # 900 frames ~ 1 min
        database.log_session(round(focus_time_secs, 1), vigilance.total_alerts, vigilance.safety_score)
        vigilance.email_sent_this_session = False # Reset email lock for new session

    return jsonify({
        "status": vigilance.status,
        "fatigue_score": vigilance.fatigue_score,
        "distraction_score": vigilance.distraction_score,
        "max_score": vigilance.max_score,
        "cognitive_state": vigilance.cognitive_state,
        "total_alerts": vigilance.total_alerts,
        "safety_score": vigilance.safety_score,
        "focus_time": round(focus_time_secs, 1)
    })

if __name__ == '__main__':
    # Run the Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)
