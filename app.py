from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import shutil
import os
import uuid
import json
import pytest
from pydantic import BaseModel
from typing import Dict, Any, List

# Import the core analysis logic
# This assumes the file structure: src/app.py and src/pose_analyzer.py
try:
    from src.pose_analyzer import analyze_video
except ImportError:
    # Critical error handling for deployment readiness
    print("FATAL: Cannot import pose_analyzer. Analysis functionality is disabled.")
    def analyze_video(path): 
        return {"error": "Analysis module (pose_analyzer.py) failed to load."}


# --- Configuration ---
app = FastAPI(
    title="PoseSync API",
    description="AI ML Server for Dance Movement Analysis using MediaPipe and FastAPI.",
    version="1.0.0"
)

# Directory to temporarily store uploaded videos. MUST be cleaned up.
UPLOAD_FOLDER = "uploaded_videos"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# --- Pydantic Schema for Response (Matching pose_analyzer output) ---

class PoseSegment(BaseModel):
    start: float
    end: float
    duration: float

class PoseSummaryDetail(BaseModel):
    total_duration_sec: float
    segments: List[PoseSegment]

class AnalysisResult(BaseModel):
    video_path: str
    total_frames: int
    fps: float
    duration_sec: float
    pose_summary: Dict[str, PoseSummaryDetail]
    raw_analysis: List[Dict[str, Any]]


# --- Endpoints ---

@app.get("/", tags=["Health Check"])
async def root():
    """Simple health check endpoint."""
    return {"status": "ok", "service": "PoseSync API is running."}

@app.post(
    "/analyze/dance",
    response_model=AnalysisResult,
    tags=["Analysis"],
    summary="Upload a video and receive movement analysis."
)
async def analyze_dance_video(file: UploadFile = File(..., description="Short dance video file (e.g., MP4, MOV).")):
    """
    Accepts a video file, saves it, processes it with the analysis engine, and returns a JSON summary.
    Includes robust file I/O and cleanup.
    """
    if not file.content_type or not file.content_type.startswith('video/'):
        raise HTTPException(status_code=400, detail="File must be a valid video type (e.g., MP4, MOV).")

    # 1. Save the uploaded file temporarily
    file_extension = os.path.splitext(file.filename)[1]
    unique_filename = f"{uuid.uuid4()}{file_extension}"
    file_path = os.path.join(UPLOAD_FOLDER, unique_filename)

    try:
        # Use shutil to write the uploaded file content to the file path efficiently
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # 2. Run the core analysis logic
        analysis_output = analyze_video(file_path)

        # 3. Handle analysis errors (e.g., module load failure, OpenCV error)
        if "error" in analysis_output:
            raise HTTPException(status_code=500, detail=f"Analysis failed: {analysis_output['error']}")

        # 4. Return the structured result
        return JSONResponse(content=analysis_output)

    except HTTPException:
        # Re-raise explicit HTTP exceptions (like 400/500)
        raise
    except Exception as e:
        # Catch unexpected server errors
        print(f"An unexpected server error occurred: {e}")
        raise HTTPException(status_code=500, detail=f"An unexpected server error occurred: {str(e)}")

    finally:
        # 5. Clean up the temporary file (CRITICAL for server hygiene and security)
        if os.path.exists(file_path):
            os.remove(file_path)


@app.get("/run_tests", tags=["Diagnostics"], summary="Run all unit tests to verify core logic.")
def run_tests_endpoint():
    """Runs all registered unit tests using pytest for quality assurance verification."""
    TEST_REPORT_FILE = "test_report.json"
    
    # Ensure temporary report file is cleaned up from prior runs
    if os.path.exists(TEST_REPORT_FILE):
        os.remove(TEST_REPORT_FILE)
        
    try:
        # Run tests in the 'src/tests/' directory.
        result = pytest.main([
            "src/tests/",
            "--json-report",
            f"--json-report-file={TEST_REPORT_FILE}",
            "--tb=no"  # Suppress internal traceback for cleaner API output
        ])

        status = "PASSED" if result == 0 else "FAILED"
        report_data = {}

        if os.path.exists(TEST_REPORT_FILE):
            with open(TEST_REPORT_FILE, "r") as f:
                report_data = json.load(f)
            os.remove(TEST_REPORT_FILE) # Clean up the report file

        return {
            "status": status,
            "pytest_exit_code": result,
            "summary": report_data.get('summary', 'No detailed report available.')
        }
    except Exception as e:
        return {"status": "ERROR", "message": f"Could not execute pytest: {str(e)}"}
