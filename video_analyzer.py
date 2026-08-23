"""
Video Analyzer module.
Processes webcam video recordings using OpenCV and MediaPipe (with Haar Cascades fallback)
to measure eye contact percentage, face centering, and visual engagement.
"""

import os
import cv2
import numpy as np
from typing import Dict, Any

# Check for MediaPipe
_has_mediapipe = False
try:
    import mediapipe as mp
    _has_mediapipe = True
except ImportError:
    _has_mediapipe = False


def analyze_video_with_mediapipe(video_path: str, max_frames: int = 150) -> Dict[str, Any]:
    """Analyze eye contact and face presence using MediaPipe Face Mesh."""
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    if total_frames <= 0:
        total_frames = 100

    step = max(1, total_frames // max_frames)

    frames_processed = 0
    face_detected_frames = 0
    eye_contact_frames = 0

    frame_idx = 0
    while cap.isOpened() and frames_processed < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            frames_processed += 1
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                face_detected_frames += 1
                landmarks = results.multi_face_landmarks[0].landmark

                # Key facial landmarks for gaze:
                # Nose tip (4), Left eye inner (133), Right eye inner (362), Chin (152), Forehead (10)
                nose = landmarks[4]
                left_eye = landmarks[133]
                right_eye = landmarks[362]

                # Approximate head pitch & yaw from relative landmark positions
                eye_center_x = (left_eye.x + right_eye.x) / 2.0
                nose_offset_x = abs(nose.x - eye_center_x)
                
                # Eye contact is true if face is facing approximately straight (low yaw/pitch deviation)
                if nose_offset_x < 0.06 and (0.25 <= nose.x <= 0.75) and (0.20 <= nose.y <= 0.80):
                    eye_contact_frames += 1

        frame_idx += 1

    cap.release()
    face_mesh.close()

    total_valid = max(1, frames_processed)
    face_presence_pct = round((face_detected_frames / total_valid) * 100, 1)
    eye_contact_pct = round((eye_contact_frames / max(1, face_detected_frames)) * 100, 1) if face_detected_frames > 0 else 0.0

    return {
        "frames_sampled": frames_processed,
        "face_presence_percentage": face_presence_pct,
        "eye_contact_percentage": eye_contact_pct,
        "method": "MediaPipe FaceMesh"
    }


def analyze_video_with_opencv(video_path: str, max_frames: int = 150) -> Dict[str, Any]:
    """Analyze video frames using OpenCV Haar Cascades (Face & Eyes detection)."""
    face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    eye_cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"

    face_cascade = cv2.CascadeClassifier(face_cascade_path)
    eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = 100

    step = max(1, total_frames // max_frames)

    frames_processed = 0
    face_detected_frames = 0
    eye_contact_frames = 0

    frame_idx = 0
    while cap.isOpened() and frames_processed < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % step == 0:
            frames_processed += 1
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Normalize histogram for invariant lighting
            gray = cv2.equalizeHist(gray)

            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=4, minSize=(60, 60))

            if len(faces) > 0:
                face_detected_frames += 1
                # Find largest face
                (fx, fy, fw, fh) = max(faces, key=lambda f: f[2] * f[3])
                
                # Check face centering (should be roughly in center half of frame)
                face_center_x = fx + (fw / 2.0)
                is_centered = (0.25 * w) <= face_center_x <= (0.75 * w)

                # Search eyes in upper half of face ROI
                roi_gray = gray[fy:fy + int(fh * 0.65), fx:fx + fw]
                eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.15, minNeighbors=3, minSize=(20, 20))

                # If both eyes or at least one clear eye + centered face is detected
                if len(eyes) >= 1 and is_centered:
                    eye_contact_frames += 1

        frame_idx += 1

    cap.release()

    total_valid = max(1, frames_processed)
    face_presence_pct = round((face_detected_frames / total_valid) * 100, 1)
    eye_contact_pct = round((eye_contact_frames / max(1, face_detected_frames)) * 100, 1) if face_detected_frames > 0 else 0.0

    return {
        "frames_sampled": frames_processed,
        "face_presence_percentage": face_presence_pct,
        "eye_contact_percentage": eye_contact_pct,
        "method": "OpenCV Haar Cascades"
    }


def analyze_video(video_path: str) -> Dict[str, Any]:
    """
    Main entry point for video analysis.
    Extracts eye contact percentage, visual presence, and engagement score.
    """
    if not video_path or not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        return {
            "eye_contact_percentage": 0.0,
            "face_presence_percentage": 0.0,
            "engagement_score": 30,
            "visual_feedback": "No video feed recorded or file is empty.",
            "method": "None"
        }

    try:
        if _has_mediapipe:
            data = analyze_video_with_mediapipe(video_path)
        else:
            data = analyze_video_with_opencv(video_path)
    except Exception as e:
        print(f"Error during video processing: {e}")
        data = analyze_video_with_opencv(video_path)

    eye_contact = data.get("eye_contact_percentage", 0.0)
    face_presence = data.get("face_presence_percentage", 0.0)

    # Compute Engagement Score (0-100)
    # Good eye contact is typically 60% - 85% in professional interviews
    if face_presence < 30:
        engagement_score = 35
        feedback = "Face was frequently out of frame. Ensure camera is centered and well lit."
    elif eye_contact >= 70:
        engagement_score = min(100, int(80 + (eye_contact - 70) * 0.6))
        feedback = "Excellent eye contact! Projected strong presence and confidence."
    elif eye_contact >= 50:
        engagement_score = min(85, int(65 + (eye_contact - 50) * 0.75))
        feedback = "Good visual connection. Try to look directly into the camera lens more consistently."
    elif eye_contact >= 30:
        engagement_score = 55
        feedback = "Moderate eye contact. Looking at screen or notes rather than camera was observed."
    else:
        engagement_score = 40
        feedback = "Low eye contact detected. Practice looking steadily toward the camera during responses."

    return {
        "eye_contact_percentage": eye_contact,
        "face_presence_percentage": face_presence,
        "engagement_score": engagement_score,
        "visual_feedback": feedback,
        "method": data.get("method", "OpenCV")
    }
