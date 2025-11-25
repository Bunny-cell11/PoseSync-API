import pytest
import numpy as np
from src.pose_analyzer import calculate_angle, analyze_video, classify_pose
from unittest.mock import patch, MagicMock
from mediapipe.framework.formats import landmark_pb2

# --- Test Utilities/Mocks ---

def create_mock_landmarks(coords: dict) -> list:
    """Creates a list of mock MediaPipe NormalizedLandmarks."""
    landmarks = [landmark_pb2.NormalizedLandmark(x=0.0, y=0.0, z=0.0) for _ in range(33)]
    for index, (x, y, z) in coords.items():
        landmarks[index].x = x
        landmarks[index].y = y
        landmarks[index].z = z
    return landmarks

# Define T-Pose coords (180 degree arm angle)
T_POSE_COORDS = {
    11: (0.1, 0.5, 0),  # Left Shoulder
    13: (0.5, 0.5, 0),  # Left Elbow
    15: (0.9, 0.5, 0),  # Left Wrist (straight line/180 degrees)
}

# Define Squat coords (approx 90 degree knee angle)
SQUAT_COORDS = {
    23: (0.5, 0.2, 0),  # Left Hip
    25: (0.5, 0.5, 0),  # Left Knee
    27: (0.5, 0.8, 0),  # Left Ankle (straight line/180 degrees - for reference)
    11: (0.1, 0.5, 0),  # Shoulder
    13: (0.5, 0.5, 0),  # Elbow
    15: (0.7, 0.7, 0),  # Wrist (bent arm)
}

# --- Tests ---

def test_angle_calculation_straight():
    """Test 180 degree calculation (e.g., straight arm/leg)."""
    # Points (0,0,0) - (1,0,0) - (2,0,0) is 180 degrees
    angle = calculate_angle([0, 0, 0], [1, 0, 0], [2, 0, 0])
    assert 179 < angle < 181

def test_angle_calculation_ninety():
    """Test 90 degree calculation (e.g., arm L-shape)."""
    # Points (0,1,0) - (0,0,0) - (1,0,0) is 90 degrees
    angle = calculate_angle([0, 1, 0], [0, 0, 0], [1, 0, 0])
    assert 89 < angle < 91

def test_pose_classification_t_pose():
    """Test pose classification identifies the T-Pose correctly."""
    landmarks = create_mock_landmarks(T_POSE_COORDS)
    # The classification logic uses keypoint indices 11, 13, 15 for the arm
    pose_name = classify_pose(landmarks)
    assert pose_name == "T-Pose (Arms Extended)"

def test_pose_classification_squat_ready():
    """Test pose classification identifies the squat state correctly."""
    landmarks = create_mock_landmarks(SQUAT_COORDS)
    # This mock should result in a squat-like state (bent knee, non-extended arm)
    pose_name = classify_pose(landmarks)
    assert pose_name == "Squat/Lunge Ready"

@patch('cv2.VideoCapture')
@patch('src.pose_analyzer.mp_pose.Pose')
def test_analyze_video_format_and_error_handling(mock_mp_pose, mock_cap):
    """
    Test the main analysis function's output format and error handling.
    This mock test focuses on the output structure, not the video processing itself.
    """
    # Mock video capture failure
    mock_cap.return_value.isOpened.return_value = False
    result = analyze_video("non_existent_video.mp4")
    assert "error" in result
    assert result["error"] == "Could not open video file."

    # Mock successful video capture (one frame)
    mock_cap.return_value.isOpened.side_effect = [True, False] # Open, then fails after one read
    mock_cap.return_value.read.return_value = (True, np.zeros((100, 100, 3), dtype=np.uint8))
    mock_cap.return_value.get.side_effect = lambda x: 30.0 if x == cv2.CAP_PROP_FPS else 1 # FPS=30, Total Frames=1

    # Mock MediaPipe successful result (using the T-Pose mock)
    mock_results = MagicMock()
    mock_results.pose_landmarks = create_mock_landmarks(T_POSE_COORDS)
    mock_mp_pose.return_value.__enter__.return_value.process.return_value = mock_results

    result = analyze_video("mock_video.mp4")
    assert "error" not in result
    assert "video_path" in result
    assert "duration_sec" in result
    assert "pose_summary" in result
    assert "raw_analysis" in result
    assert result["pose_summary"]["T-Pose (Arms Extended)"]["total_duration_sec"] > 0
    assert result["raw_analysis"][0]["pose"] == "T-Pose (Arms Extended)"
