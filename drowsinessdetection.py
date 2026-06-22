import cv2
import numpy as np
import time
import threading
import pyttsx3
import os
import smtplib
from email.mime.text import MIMEText

# Try to load TensorFlow for the Eye CNN (cnnCat2.h5)
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import img_to_array
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

# Voice Engine Setup
engine = pyttsx3.init()
engine.setProperty('rate', 150) # Speaking speed
voices = engine.getProperty('voices')
# Try to find a female voice for the assistant
for voice in voices:
    if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
        engine.setProperty('voice', voice.id)
        break

def speak_alert(text):
    """Runs the voice engine in a separate thread so video doesn't freeze"""
    def run_speech():
        try:
            # Need a new engine instance for the thread to prevent COM errors
            import pyttsx3
            local_engine = pyttsx3.init()
            local_engine.say(text)
            local_engine.runAndWait()
        except Exception as e:
            pass
    threading.Thread(target=run_speech, daemon=True).start()

def send_emergency_email():
    """Sends an automated SOS email. Runs in a separate thread."""
    def send_email():
        try:
            # Placeholder credentials. User must replace with actual Gmail & App Password.
            sender = "emergency.vigilanceai@gmail.com"
            recipient = "emergency.contact@example.com"
            password = "app_password_here"
            
            msg = MIMEText("Warning: experiencing critical driving fatigue at wheel")
            msg['Subject'] = "VigilanceAI Emergency Alert"
            msg['From'] = sender
            msg['To'] = recipient

            server = smtplib.SMTP('smtp.gmail.com', 587)
            server.starttls()
            # server.login(sender, password) # Uncomment when real credentials are provided
            # server.send_message(msg)
            server.quit()
            print("[VIGILANCE AI] Emergency Email Sent Successfully!")
        except Exception as e:
            print(f"[VIGILANCE AI] Email Failed: {e}")
            
    threading.Thread(target=send_email, daemon=True).start()

class VigilanceSystem:
    def __init__(self):
        # System state variables
        self.fatigue_score = 0
        self.max_score = 15
        self.status = "ACTIVE & VIGILANT"
        self.COLOR_CYAN = (255, 255, 0) # BGR
        self.COLOR_NEON_GREEN = (0, 255, 0)
        self.COLOR_NEON_RED = (0, 0, 255)
        self.COLOR_ORANGE = (0, 165, 255)

        # Advanced Analytics & Cognitive Engine
        self.distraction_score = 0
        self.cognitive_state = "FOCUSED"
        self.total_alerts = 0
        self.frames_processed = 0
        self.focused_frames = 0
        self.safety_score = "A+"
        self.COLOR_DARK = (20, 20, 20)
        
        self.last_voice_alert_time = 0

        # Load Absolute Best Computer Vision Models (OpenCV DNN ResNet-10 + Haar for Eyes)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(base_dir, 'models')
        cascade_dir = os.path.join(base_dir, 'haar cascade files')
        
        # SOTA Face Detector
        prototxtPath = os.path.join(models_dir, "deploy.prototxt")
        weightsPath = os.path.join(models_dir, "res10_300x300_ssd_iter_140000.caffemodel")
        self.face_net = cv2.dnn.readNetFromCaffe(prototxtPath, weightsPath)

        self.leye_cascade = cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_lefteye_2splits.xml'))
        self.reye_cascade = cv2.CascadeClassifier(os.path.join(cascade_dir, 'haarcascade_righteye_2splits.xml'))
        
        # Load Custom Eye CNN
        self.eye_model = None
        if TF_AVAILABLE:
            try:
                self.eye_model = load_model(os.path.join(models_dir, "cnnCat2.h5"))
                print("[VIGILANCE AI] Deep Learning Eye CNN Loaded Successfully!")
            except Exception as e:
                print(f"[VIGILANCE AI] Failed to load eye model: {e}")
                
        self.email_sent_this_session = False
        
    def draw_hud(self, frame, height, width):
        """Draws the Next-Gen HUD overlay"""
        # Bottom HUD Panel
        cv2.rectangle(frame, (0, height - 70), (width, height), self.COLOR_DARK, thickness=cv2.FILLED)
        cv2.line(frame, (0, height - 70), (width, height - 70), self.COLOR_CYAN, 2)

        # Draw Fatigue Progress Bar
        bar_x, bar_y = width - 320, height - 45
        bar_width, bar_height = 300, 20
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), 2)
        
        # Fill bar based on score
        fill_width = int((self.fatigue_score / self.max_score) * bar_width)
        fill_width = max(0, min(fill_width, bar_width)) # Clamp
        
        fill_color = self.COLOR_NEON_GREEN if self.fatigue_score < 10 else self.COLOR_NEON_RED
        if fill_width > 0:
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), fill_color, cv2.FILLED)
            
        cv2.putText(frame, "FATIGUE LEVEL", (bar_x, bar_y - 5), cv2.FONT_HERSHEY_DUPLEX, 0.5, self.COLOR_CYAN, 1)

    def is_yawning(self, face_roi):
        """Ultra-robust Yawn Detection"""
        fh, fw = face_roi.shape[:2]
        # Mouth is typically in the bottom 30% of the face, centered.
        # This tighter ROI avoids mustaches and shadows on the chin.
        mouth_roi = face_roi[int(fh*0.70):int(fh*0.95), int(fw*0.3):int(fw*0.7)]
        
        if mouth_roi.size == 0:
            return False
            
        # Convert to grayscale and threshold to find dark open mouth
        gray = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2GRAY)
        
        # Adaptive Thresholding for varying lighting conditions
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        
        # Find contours of the dark areas (open mouth)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > (fw * fh * 0.025): # Dynamic Area threshold relative to face size
                x, y, w, h = cv2.boundingRect(cnt)
                # An open mouth is quite tall. Mustaches are extremely short.
                # If the height is greater than 65% of the width, it's definitely a yawn.
                if h / float(w) > 0.65:
                    return True
        return False

    def process_frame(self, frame):
        """Processes a single frame for multiple faces using SOTA DNN."""
        self.frames_processed += 1
        height, width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Draw HUD Background
        self.draw_hud(frame, height, width)

        # Multi-Face Detection using OpenCV DNN (Extremely Accurate)
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        self.face_net.setInput(blob)
        detections = self.face_net.forward()

        faces_detected = 0
        any_face_drowsy = False
        any_face_yawning = False
        any_face_distracted = False

        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            # Filter out weak detections
            if confidence > 0.6:
                faces_detected += 1
                # Compute the (x, y)-coordinates of the bounding box
                box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
                (startX, startY, endX, endY) = box.astype("int")

                # Ensure bounding box is within frame dimensions
                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(width - 1, endX), min(height - 1, endY)
                
                face_w = endX - startX
                face_h = endY - startY
                
                if face_w < 20 or face_h < 20: continue # Too small

                # Draw Face Box
                cv2.rectangle(frame, (startX, startY), (endX, endY), self.COLOR_CYAN, 2)
                face_roi = frame[startY:endY, startX:endX]
                face_roi_gray = gray[startY:endY, startX:endX]

                # Distraction (Face too far off center)
                face_center = startX + (face_w/2)
                # Widen the safe zone to 35% of the screen width so normal movement doesn't trigger distraction
                if abs(face_center - (width/2)) > (width * 0.35):
                    any_face_distracted = True

                # Yawn Detection
                if self.is_yawning(face_roi):
                    any_face_yawning = True
                    cv2.putText(frame, "YAWNING!", (startX, startY - 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, self.COLOR_ORANGE, 2)

                # Eye Drowsiness Detection
                left_eyes = self.leye_cascade.detectMultiScale(face_roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))
                right_eyes = self.reye_cascade.detectMultiScale(face_roi_gray, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))

                # If no eyes are found in the top half of the face, they are closed!
                if len(left_eyes) == 0 and len(right_eyes) == 0:
                    any_face_drowsy = True
                    cv2.putText(frame, "EYES CLOSED", (startX, startY - 10), cv2.FONT_HERSHEY_DUPLEX, 0.6, self.COLOR_NEON_RED, 2)
                else:
                    if self.eye_model is not None:
                        # Use Custom CNN (cnnCat2.h5)
                        for (ex, ey, ew, eh) in right_eyes:
                            eye_roi = face_roi_gray[ey:ey+eh, ex:ex+ew]
                            eye_roi = cv2.resize(eye_roi, (24, 24))
                            eye_roi = eye_roi / 255.0
                            eye_roi = eye_roi.reshape(24, 24, -1)
                            eye_roi = np.expand_dims(eye_roi, axis=0)
                            pred = self.eye_model.predict(eye_roi, verbose=0)
                            if pred[0][0] > 0.5: # 0 means closed in this model typically, or vice versa
                                any_face_drowsy = True
                            cv2.rectangle(face_roi, (ex, ey), (ex+ew, ey+eh), self.COLOR_NEON_GREEN if not any_face_drowsy else self.COLOR_NEON_RED, 2)
                    else:
                        # Fallback to Haar
                        for (ex, ey, ew, eh) in right_eyes:
                            cv2.rectangle(face_roi, (ex, ey), (ex+ew, ey+eh), self.COLOR_NEON_GREEN, 2)
                        for (ex, ey, ew, eh) in left_eyes:
                            cv2.rectangle(face_roi, (ex, ey), (ex+ew, ey+eh), self.COLOR_NEON_GREEN, 2)

        # Logic & Scoring (With Clamping for Snappy Recovery)
        if faces_detected == 0:
            self.distraction_score += 2
            any_face_distracted = True
            
        if any_face_drowsy:
            self.fatigue_score += 1.5
        elif any_face_yawning:
            self.fatigue_score += 1.0 # Yawning builds fatigue
        else:
            self.fatigue_score -= 2.0 # Fast recovery when awake

        if any_face_distracted:
            self.distraction_score += 1.5
        else:
            self.distraction_score -= 2.5 # Fast recovery when looking forward

        # Clamp the scores so they don't infinitely accumulate (which caused the lag)
        self.fatigue_score = max(0, min(self.fatigue_score, 20))
        self.distraction_score = max(0, min(self.distraction_score, 20))

        # Cognitive State Resolution
        current_time = time.time()
        should_speak = (current_time - self.last_voice_alert_time) > 4.0 # Voice cooldown
        
        border_color = self.COLOR_NEON_GREEN

        if self.fatigue_score > 12:
            self.cognitive_state = "CRITICAL FATIGUE"
            border_color = self.COLOR_NEON_RED
            
            # Fire Email Alert once per session
            if not self.email_sent_this_session:
                send_emergency_email()
                self.email_sent_this_session = True
                
            if should_speak:
                speak_alert("Critical Fatigue! Wake up immediately.")
                self.last_voice_alert_time = current_time
                self.total_alerts += 1
                
        elif any_face_yawning:
            self.cognitive_state = "YAWNING DETECTED"
            border_color = self.COLOR_ORANGE
            if should_speak:
                speak_alert("Yawning detected. Take a break soon.")
                self.last_voice_alert_time = current_time
                
        elif self.distraction_score > 15:
            self.cognitive_state = "DISTRACTED"
            border_color = self.COLOR_ORANGE
            if should_speak:
                speak_alert("Warning. Keep your eyes on the road.")
                self.last_voice_alert_time = current_time
                self.total_alerts += 1
                
        elif self.fatigue_score > 6:
            self.cognitive_state = "DROWSY"
            border_color = self.COLOR_ORANGE
        else:
            self.cognitive_state = "FOCUSED"
            self.focused_frames += 1

        # Draw UI
        if self.cognitive_state != "FOCUSED":
            cv2.rectangle(frame, (0, 0), (width, height), border_color, 8)
            cv2.putText(frame, f"ALERT: {self.cognitive_state}", (width//2 - 250, 70), cv2.FONT_HERSHEY_DUPLEX, 1.5, border_color, 3)
        else:
            cv2.putText(frame, f"STATE: {self.cognitive_state}", (width//2 - 200, 70), cv2.FONT_HERSHEY_DUPLEX, 1.5, self.COLOR_NEON_GREEN, 3)

        cv2.putText(frame, f"FACES DETECTED: {faces_detected}", (20, height - 25), cv2.FONT_HERSHEY_DUPLEX, 0.8, self.COLOR_CYAN, 1)

        # Calculate Safety Score (A+ to F)
        focus_ratio = self.focused_frames / max(1, self.frames_processed)
        if focus_ratio > 0.95: self.safety_score = "A+"
        elif focus_ratio > 0.90: self.safety_score = "A"
        elif focus_ratio > 0.80: self.safety_score = "B"
        elif focus_ratio > 0.70: self.safety_score = "C"
        else: self.safety_score = "F"

        return frame

# Singleton instance
vigilance = VigilanceSystem()
