import tkinter as tk
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pygame
import smtplib
import ssl
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import time
from PIL import Image, ImageTk


# ===========================
# Global Variables
# ===========================
SENDER_EMAIL = "hussammelhemapp@gmail.com"
SENDER_PASSWORD = "xebfmsgrwpkedlla"
ALERT_SOUND_PATH = r"C:\Users\USER\Downloads\0002072.mp3"

ALERT_DELAY = 3   # Seconds before playing alert
EMERGENCY_DELAY = 6  # Seconds before sending email


# ===========================
# Tkinter Input Window
# ===========================
def get_user_input():
    global user_name, RECEIVER_EMAIL

    def submit():
        nonlocal entry_name, entry_email, window
        name = entry_name.get()
        email_prefix = entry_email.get()

        if email_prefix.endswith("@gmail.com"):
            email = email_prefix
        else:
            email = email_prefix + "@gmail.com"

        # Save to globals
        globals()["user_name"] = name
        globals()["RECEIVER_EMAIL"] = email

        window.destroy()

    window = tk.Tk()
    window.title("User Input")
    window.geometry("1024x1024")

    # Show logo
    image = Image.open(r"C:\Users\USER\Desktop\DDD.png")
    image = ImageTk.PhotoImage(image)
    tk.Label(window, image=image).pack()

    # Name input
    tk.Label(window, text="Enter your name:").pack(pady=5)
    entry_name = tk.Entry(window, width=30)
    entry_name.pack(pady=5)

    # Email input
    tk.Label(window, text="Enter email (without @gmail.com):").pack(pady=5)
    entry_email = tk.Entry(window, width=30)
    entry_email.pack(pady=5)

    # Submit button
    tk.Button(window, text="Submit", command=submit).pack(pady=20)

    window.mainloop()

    return user_name, RECEIVER_EMAIL


# ===========================
# Sound Functions
# ===========================
def init_sound():
    pygame.mixer.init()


def play_alert():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.load(ALERT_SOUND_PATH)
        pygame.mixer.music.play(-1)


def stop_alert():
    if pygame.mixer.music.get_busy():
        pygame.mixer.music.stop()


# ===========================
# Email Function
# ===========================
def send_email_alert(user_name, receiver_email):
    subject = "⚠️ Driver Drowsiness Alert"
    body = f"Alert: {user_name} has their eyes closed for more than 10 seconds. Please intervene immediately!"

    msg = MIMEMultipart()
    msg["From"] = SENDER_EMAIL
    msg["To"] = receiver_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.sendmail(SENDER_EMAIL, receiver_email, msg.as_string())
        print("📧 Email sent successfully!")


# ===========================
# Eye ROI Preprocessing
# ===========================
def preprocess_roi(roi):
    roi = cv2.resize(roi, (224, 224))
    roi = roi / 255.0
    roi = np.expand_dims(roi, axis=0)
    return roi


# ===========================
# Camera Loop
# ===========================
def run_camera(user_name, receiver_email):
    # Load model and cascades
    eye_model = load_model("drowsiness_model.keras")
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

    cap = cv2.VideoCapture(0)
    eye_closed_start_time = None
    email_sent = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            roi_gray = gray[y:y + h, x:x + w]
            roi_color = frame[y:y + h, x:x + w]

            eyes = eye_cascade.detectMultiScale(roi_gray)
            eye_closed_detected = False

            for (ex, ey, ew, eh) in eyes:
                eye_roi = roi_color[ey:ey + eh, ex:ex + ew]
                processed_eye = preprocess_roi(eye_roi)
                pred = eye_model.predict(processed_eye)[0][0]
                eye_status = "Open" if pred < 0.5 else "Closed"

                if eye_status == "Closed":
                    eye_closed_detected = True

                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

            # Timing logic
            if not eye_closed_detected:
                if eye_closed_start_time is None:
                    eye_closed_start_time = time.time()
                elif time.time() - eye_closed_start_time >= ALERT_DELAY:
                    play_alert()
                    cv2.putText(frame, "ALERT! Eyes Closed > 3s", (x, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                elapsed_time = time.time() - eye_closed_start_time
                if elapsed_time >= EMERGENCY_DELAY and not email_sent:
                    send_email_alert(user_name, receiver_email)
                    email_sent = True
            else:
                eye_closed_start_time = None
                stop_alert()
                email_sent = False

        cv2.imshow("Driver Monitor", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    pygame.mixer.quit()


# ===========================
# Main
# ===========================
def main():
    user_name, receiver_email = get_user_input()
    print(f"\nHello {user_name}! Alerts will be sent to {receiver_email}\n")

    init_sound()
    run_camera(user_name, receiver_email)


if __name__ == "__main__":
    main()