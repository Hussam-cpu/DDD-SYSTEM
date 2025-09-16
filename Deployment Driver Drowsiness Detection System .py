import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pygame
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import time

# ===========================
# User input
# ===========================
user_name = input("Enter your name: ")
email_prefix = input("Enter the trusted party's email (without @gmail.com): ")

# Automatically add @gmail.com
RECEIVER_EMAIL = email_prefix + "@gmail.com"

print(f"\nHello {user_name}! Alerts will be sent to {RECEIVER_EMAIL}\n")

# ===========================
# Load the model
# ===========================
# eye_model = load_model("eye_model.keras")
eye_model = load_model("drowsiness_model.keras")

# ===========================
# Load Haar Cascades
# ===========================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

# ===========================
# Initialize pygame for sound
# ===========================
pygame.mixer.init()
ALERT_SOUND_PATH = r"C:\Users\USER\Downloads\0002072.mp3"

def play_alert():
    """Play alert sound if not already playing"""
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.load(ALERT_SOUND_PATH)
        pygame.mixer.music.play(-1)  # -1 to repeat until stopped

def stop_alert():
    """Stop alert sound"""
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()

# ===========================
# ROI preprocessing for CNN
# ===========================
def preprocess_roi(roi):
    roi = cv2.resize(roi, (224, 224))
    roi = roi / 255.0
    roi = np.expand_dims(roi, axis=0)
    return roi

# ===========================
# Email settings
# ===========================
SENDER_EMAIL = "hussammelhemapp@gmail.com"
SENDER_PASSWORD = "xebfmsgrwpkedlla"  # Gmail App Password required

def send_email_alert():
    subject = "⚠️ Driver Drowsiness Alert"
    # body = "Alert: The driver has their eyes closed for more than 10 seconds. Please intervene immediately!"
    body = f"Alert: {user_name} has their eyes closed for more than 10 seconds. Please intervene immediately!"

    msg = MIMEMultipart()
    msg["From"] = SENDER_EMAIL
    msg["To"] = RECEIVER_EMAIL
    msg["Subject"] = subject

    msg.attach(MIMEText(body, "plain"))

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, msg.as_string())
        print("📧 Email sent successfully!")

# ===========================
# Open camera
# ===========================
cap = cv2.VideoCapture(0)

# ===========================
# Timing variables
# ===========================
eye_closed_start_time = None
ALERT_DELAY = 3    # seconds before alert
EMERGENCY_DELAY = 10  # seconds before sending email
email_sent = False

# ===========================
# Eye closure detection loop
# ===========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        eyes = eye_cascade.detectMultiScale(roi_gray)
        eye_closed_detected = False

        for (ex, ey, ew, eh) in eyes:
            eye_roi = roi_color[ey:ey+eh, ex:ex+ew]
            processed_eye = preprocess_roi(eye_roi)
            pred = eye_model.predict(processed_eye)[0][0]
            eye_status = "Open" if pred < 0.5 else "Closed"

            if eye_status == "Closed":
                eye_closed_detected = True

            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0, 255, 0), 2)

        # ===========================
        # Time logic
        # ===========================
        if not eye_closed_detected:  # Eye is open
            if eye_closed_start_time is None:
                eye_closed_start_time = time.time()  # start time of closure
            elif time.time() - eye_closed_start_time >= ALERT_DELAY:
                play_alert()
                cv2.putText(frame, "ALERT! Eyes Closed > 3s", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            # Send email after 6 seconds of closure
            elapsed_time = time.time() - eye_closed_start_time
            if elapsed_time >= 6 and not email_sent:
                send_email_alert()
                email_sent = True
        else:  # Eye is closed
            eye_closed_start_time = None
            stop_alert()
            email_sent = False  # reset for next detection

    cv2.imshow("Driver Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pygame.mixer.quit()










