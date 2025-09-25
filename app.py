import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, render_template, Response, request

app = Flask(__name__)

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Function to calculate angle
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

# Track counters & stages
counters = {"bicep_left": 0, "bicep_right": 0, "raise": 0, "rotation": 0}
stages = {"bicep_left": None, "bicep_right": None, "raise": None, "rotation": None}

# Selected exercise (default bicep curl)
selected_exercise = "bicep"

def gen_frames():
    global selected_exercise
    cap = cv2.VideoCapture(0)

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            success, frame = cap.read()
            if not success:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            try:
                landmarks = results.pose_landmarks.landmark

                # LEFT ARM
                shoulder_L = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                              landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
                elbow_L = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                           landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
                wrist_L = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                           landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]

                # RIGHT ARM
                shoulder_R = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                              landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
                elbow_R = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                           landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
                wrist_R = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                           landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

                # HIPs
                hip_L = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
                hip_R = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                         landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

                # Angles
                angle_L = calculate_angle(shoulder_L, elbow_L, wrist_L)
                angle_R = calculate_angle(shoulder_R, elbow_R, wrist_R)
                angle_raise_L = calculate_angle(hip_L, shoulder_L, elbow_L)
                angle_raise_R = calculate_angle(hip_R, shoulder_R, elbow_R)

                # ================= EXERCISES =================
                if selected_exercise == "bicep":
                    if angle_L > 160:
                        stages["bicep_left"] = "down"
                    if angle_L < 30 and stages["bicep_left"] == "down":
                        stages["bicep_left"] = "up"
                        counters["bicep_left"] += 1

                    if angle_R > 160:
                        stages["bicep_right"] = "down"
                    if angle_R < 30 and stages["bicep_right"] == "down":
                        stages["bicep_right"] = "up"
                        counters["bicep_right"] += 1

                elif selected_exercise == "raise":
                    avg_raise = (angle_raise_L + angle_raise_R) / 2
                    if avg_raise > 70:
                        stages["raise"] = "down"
                    if avg_raise < 30 and stages["raise"] == "down":
                        stages["raise"] = "up"
                        counters["raise"] += 1

                elif selected_exercise == "rotation":
                    rotation_angle = calculate_angle(shoulder_L, elbow_L, wrist_L)
                    if rotation_angle > 150:
                        stages["rotation"] = "out"
                    if rotation_angle < 60 and stages["rotation"] == "out":
                        stages["rotation"] = "in"
                        counters["rotation"] += 1

                # ================= Display =================
                cv2.rectangle(image, (0,0), (400,150), (245,117,16), -1)
                cv2.putText(image, f"L-CURLS: {counters['bicep_left']}", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                cv2.putText(image, f"R-CURLS: {counters['bicep_right']}", (10,60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                cv2.putText(image, f"RAISES: {counters['raise']}", (10,90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                cv2.putText(image, f"ROTATIONS: {counters['rotation']}", (10,120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            except:
                pass

            # Draw skeleton
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                      mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2),
                                      mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))

            # Stream to web
            ret, buffer = cv2.imencode('.jpg', image)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/set_exercise', methods=['POST'])
def set_exercise():
    global selected_exercise
    selected_exercise = request.form.get("exercise")
    return ("", 204)

if __name__ == "__main__":
    app.run(debug=True)
