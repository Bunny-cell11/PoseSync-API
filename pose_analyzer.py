import cv2
import mediapipe as mp
import numpy as np
import json
import os
from typing import Dict, Any, List

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose

# --- Helper Functions ---

def calculate_angle(a: List[float], b: List[float], c: List[float]) -> float:
    """
    Calculates the angle in degrees between three keypoints (A, B, C), with B being the pivot.
    Uses only 2D coordinates (x, y) for simplicity in pose analysis.
    """
    a = np.array(a[:2])  # First point (e.g., shoulder), using 2D
    b = np.array(b[:2])  # Middle point (e.g., elbow), using 2D
    c = np.array(c[:2])  # End point (e.g., wrist), using 2D

    # Calculate vectors
    ba = a - b
    bc = c - b

    # Calculate cosine of the angle using the dot product formula
    # np.clip handles potential floating point errors outside [-1, 1] range
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle_rad = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    angle_deg = np.degrees(angle_rad)

    return angle_deg

def classify_pose(landmarks: List[mp.framework.formats.landmark_pb2.NormalizedLandmark]) -> str:
    """
    Classifies a specific standard pose based on keypoint angles (geometric analysis).
    """
    try:
        # Helper to get (x, y, z) coordinates from a landmark list by index
        get_coord = lambda idx: [landmarks[idx].x, landmarks[idx].y, landmarks[idx].z]

        # 1. T-Pose Check (Arms fully extended)
        l_sh = get_coord(mp_pose.PoseLandmark.LEFT_SHOULDER.value)
        l_el = get_coord(mp_pose.PoseLandmark.LEFT_ELBOW.value)
        l_wr = get_coord(mp_pose.PoseLandmark.LEFT_WRIST.value)
        left_arm_angle = calculate_angle(l_sh, l_el, l_wr)

        # 2. Squat/Lunge Check (Leg bent)
        l_hi = get_coord(mp_pose.PoseLandmark.LEFT_HIP.value)
        l_kn = get_coord(mp_pose.PoseLandmark.LEFT_KNEE.value)
        l_an = get_coord(mp_pose.PoseLandmark.LEFT_ANKLE.value)
        left_leg_angle = calculate_angle(l_hi, l_kn, l_an)

        # --- Classification Logic ---
        
        # T-Pose: Arm is nearly straight (160-190 degrees)
        if 160 < left_arm_angle < 190:
            return "T-Pose (Arms Extended)"

        # Squat/Lunge Ready: Leg is significantly bent (80-120 degrees)
        if 80 < left_leg_angle < 120 and left_arm_angle < 150:
             return "Squat/Lunge Ready"
        
        return "Neutral/Movement"

    except Exception:
        # Handle cases where keypoints might not be reliably visible
        return "Not Detected"

# --- Main Analysis Function ---

def analyze_video(video_path: str) -> Dict[str, Any]:
    """
    Main function to process the video, detect poses frame-by-frame, and summarize.
    """
    detected_poses: Dict[str, List[float]] = {} # {pose_name: [start_time_1, end_time_1, start_time_2, ...]}
    frame_count = 0
    fps = 30 # Default
    previous_pose = "" # Track the pose of the previous frame

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": "Could not open video file."}

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                break

            # Process image with MediaPipe
            image.flags.writeable = False
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = pose.process(image)
            image.flags.writeable = True
            
            current_time = round(frame_count / fps, 2)
            current_pose = "Not Detected"

            if results.pose_landmarks:
                current_pose = classify_pose(results.pose_landmarks.landmark)

            # --- Pose Aggregation Logic ---
            if current_pose != previous_pose:
                # 1. End the previous segment if it was a valid pose change
                if previous_pose and previous_pose != "Not Detected" and len(detected_poses.get(previous_pose, [])) % 2 != 0:
                    detected_poses[previous_pose].append(current_time)
                    
                # 2. Start a new segment if the current pose is valid
                if current_pose and current_pose != "Not Detected":
                    detected_poses.setdefault(current_pose, []).append(current_time)
            
            # If we are on the last frame, ensure the current segment is closed
            if frame_count == total_frames - 1 and current_pose and current_pose != "Not Detected" and len(detected_poses.get(current_pose, [])) % 2 != 0:
                 detected_poses[current_pose].append(current_time)


            previous_pose = current_pose
            frame_count += 1
    
    cap.release()

    # --- Final Summary Formatting ---
    final_summary: Dict[str, Dict[str, Any]] = {}
    for pose, timestamps in detected_poses.items():
        segments = []
        total_duration = 0.0
        
        # Timestamps are [start1, end1, start2, end2, ...]
        # Process in pairs (start, end)
        for i in range(0, len(timestamps) - 1, 2): 
            start = timestamps[i]
            end = timestamps[i+1]
            duration = end - start
            
            # Only include segments with positive duration
            if duration > 0.01: 
                total_duration += duration
                segments.append({"start": start, "end": end, "duration": round(duration, 2)})

        if total_duration > 0 and segments:
            final_summary[pose] = {
                "total_duration_sec": round(total_duration, 2),
                "segments": segments
            }

    summary = {
        "video_path": os.path.basename(video_path),
        "total_frames": total_frames,
        "fps": round(fps, 2),
        "duration_sec": round(total_frames / fps, 2),
        "pose_summary": final_summary,
        # Note: 'raw_analysis' is simplified here, but in production, would hold frame-by-frame data
        "raw_analysis": [{"info": "See pose_summary for segment details."}] 
    }

    return summary

if __name__ == '__main__':
    # Simple test execution locally (requires a video file in the parent directory)
    TEST_VIDEO = "../sample_video.mp4"
    if os.path.exists(TEST_VIDEO):
        print(f"Running analysis on {TEST_VIDEO}...")
        analysis = analyze_video(TEST_VIDEO)
        print(json.dumps(analysis, indent=4))
    else:
        print(f"Test video not found at {TEST_VIDEO}. Skipping local run.")
