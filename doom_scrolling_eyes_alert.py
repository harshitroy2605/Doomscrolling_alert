import cv2
import mediapipe as mp
import time
from collections import deque
import pygame


# =====================
# CONFIG
# =====================
CALIBRATION_FRAMES = 40
EYE_DOWN_THRESHOLD = 0.006  # non specs: 0.010 | specs: 0.008
DOWN_TIME_THRESHOLD = 5
SMOOTHING_WINDOW = 5
VIDEO_PATH = "interrupt.mp4"
AUDIO_PATH = "interrupt.mp3"

# =====================
# MediaPipe
# =====================
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)

# =====================
# Helpers
# =====================
def eye_down_distance(lm):
    iris = lm[468]
    eye_bottom = lm[145]
    return eye_bottom.y - iris.y

# =====================
# Setup
# =====================
cap = cv2.VideoCapture(0)
video_cap = None

pygame.mixer.init()
pygame.mixer.music.load(AUDIO_PATH)


eye_buffer = deque(maxlen=SMOOTHING_WINDOW)
baseline_eye = []
eye_base = 0
calibrated = False

down_start = None
video_playing = False

print("👀 Eyes-down doomscroll detection")

# =====================
# Loop
# =====================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    eyes_down = False

    if results.multi_face_landmarks:
        lm = results.multi_face_landmarks[0].landmark
        dist = eye_down_distance(lm)
        eye_buffer.append(dist)
        dist_smooth = sum(eye_buffer) / len(eye_buffer)

        # ---------------------
        # Calibration
        # ---------------------
        if not calibrated:
            baseline_eye.append(dist_smooth)
            cv2.putText(frame, "Calibrating eyes (look straight)...",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255,255,0), 2)
            if len(baseline_eye) >= CALIBRATION_FRAMES:
                eye_base = sum(baseline_eye) / len(baseline_eye)
                calibrated = True

        # ---------------------
        # Detection
        # ---------------------
        else:
            eye_delta = eye_base - dist_smooth
            eyes_down = eye_delta > EYE_DOWN_THRESHOLD

            cv2.putText(frame, f"Eye Δ: {eye_delta:.3f}",
                        (30, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0,255,255), 2)

            if eyes_down:
                if down_start is None:
                    down_start = time.time()
            else:
                down_start = None

            if down_start:
                elapsed = time.time() - down_start
                cv2.putText(frame, f"Time: {elapsed:.1f}s",
                            (30, 80), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0,0,255), 2)
                print(f"Time: {elapsed:.1f}s")

    # =====================
    # VIDEO INTERRUPTION LOGIC
    # =====================
    if down_start and (time.time() - down_start) >= DOWN_TIME_THRESHOLD:
        if not video_playing:
            video_cap = cv2.VideoCapture(VIDEO_PATH)
            pygame.mixer.music.play(-1) 
            video_playing = True
    else:
        if video_playing:
            pygame.mixer.music.stop()
            video_cap.release()
            cv2.destroyWindow("STOP DOOMSCROLLING")
            video_playing = False

    if video_playing and video_cap:
        ret_vid, vid_frame = video_cap.read()
        if not ret_vid:
            video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_vid, vid_frame = video_cap.read()

        cv2.imshow("STOP DOOMSCROLLING", vid_frame)

    # =====================
    # Webcam feed
    # =====================
    cv2.imshow("Eyes Down Fixed", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

# =====================
# Cleanup
# =====================
cap.release()
if video_cap:
    video_cap.release()
cv2.destroyAllWindows()
