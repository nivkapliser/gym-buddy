from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import io
import cv2
import json
import numpy as np
import os
import base64
import threading
from collections import deque

from .db import init_db, add_session, get_sessions, delete_session, get_stats
from .landmark_classifier import LandmarkClassifier
from .rep_counter import ExerciseRepCounter

app = FastAPI(title="Gym Buddy API")

# Enable CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# classifier: None while loading, "failed" on error, else LandmarkClassifier
classifier = None
# Legacy server-side MediaPipe detector, built lazily only if an old-protocol
# frame message arrives (the landmark protocol doesn't need it)
detector = None
detector_lock = threading.Lock()

SEQUENCE_LENGTH = 30
CLASSIFY_EVERY_N_FRAMES = 3

EXERCISES_INFO = [
    {
        "id": "squats",
        "name": "Squats",
        "target": "Quadriceps, Glutes, Hamstrings",
        "guide": "Feet shoulder-width apart. Hinge hips back, bend knees, and lower until thighs are parallel to the ground. Keep your chest up and back flat.",
        "primary_angle": "Knee Angle"
    },
    {
        "id": "push-ups",
        "name": "Push-Ups",
        "target": "Chest, Shoulders, Triceps, Core",
        "guide": "Start in a high plank. Lower chest to the floor by bending elbows to 90 degrees. Push back up to return, keeping body straight.",
        "primary_angle": "Elbow Angle"
    },
    {
        "id": "pull-ups",
        "name": "Pull-Ups",
        "target": "Latissimus Dorsi, Biceps, Trapezius",
        "guide": "Hang from a pull-up bar with palms facing away. Pull your body up until your chin clears the bar, then lower slowly back to dead hang.",
        "primary_angle": "Elbow Angle"
    },
    {
        "id": "triceps-dips",
        "name": "Triceps Dips",
        "target": "Triceps, Anterior Deltoids, Chest",
        "guide": "Support body on parallel bars or bench. Lower body by bending arms to 90 degrees. Press back up fully extending the elbows.",
        "primary_angle": "Elbow Angle"
    },
    {
        "id": "deadlift",
        "name": "Deadlift",
        "target": "Hamstrings, Glutes, Spinal Erectors, Traps",
        "guide": "Stand mid-foot under bar. Bend and grab bar, keeping spine flat. Lift by pushing feet down and extending hips to a standing position.",
        "primary_angle": "Hip Angle"
    },
    {
        "id": "triceps-pushdown",
        "name": "Triceps Pushdown",
        "target": "Triceps Brachii",
        "guide": "Stand facing cable pulley. Grip bar with elbows bent at 90 degrees at your sides. Push down until arms are fully extended.",
        "primary_angle": "Elbow Angle"
    }
]

def load_classifier_bg():
    global classifier
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        encoder_path = os.path.join(project_root, 'label_encoder.npy')
        model_path = os.path.join(project_root, 'exercise_model.h5')

        if not os.path.exists(encoder_path) or not os.path.exists(model_path):
            print("Model files not found. Classifier will be offline.")
            classifier = "failed"
            return

        classifier = LandmarkClassifier.load(model_path, encoder_path)
        print("TensorFlow model loaded successfully in background thread.")
    except Exception as e:
        print(f"Error loading model in background: {str(e)}")
        classifier = "failed"


def get_legacy_detector():
    """Build the server-side MediaPipe detector on first legacy frame message."""
    global detector
    if not isinstance(classifier, LandmarkClassifier):
        return classifier  # None (loading) or "failed"
    with detector_lock:
        if detector is None:
            try:
                from src.exercise_detector import ExerciseDetector
                detector = ExerciseDetector(classifier=classifier)
            except Exception as e:
                print(f"Error building legacy detector: {str(e)}")
                detector = "failed"
        return detector

@app.on_event("startup")
async def startup_event():
    try:
        # Initialize SQLite database
        init_db()
        print("Database initialized. Starting background model load...")
        
        # Start background thread to load TensorFlow
        thread = threading.Thread(target=load_classifier_bg)
        thread.daemon = True
        thread.start()
    except Exception as e:
        print(f"Error in startup: {str(e)}")

@app.get("/api/exercises")
async def get_exercises():
    """Retrieve metadata and instructions for supported exercises."""
    return EXERCISES_INFO

@app.get("/api/history")
async def get_workout_history():
    """Retrieve list of logged workout sessions."""
    return get_sessions()

@app.post("/api/history")
async def save_workout_session(data: dict):
    """Save a workout session."""
    exercise = data.get("exercise")
    reps = data.get("reps")
    duration = data.get("duration")
    confidence = data.get("confidence", 1.0)
    timestamp = data.get("timestamp", None)
    
    if not exercise or reps is None or duration is None:
        raise HTTPException(status_code=400, detail="Missing required session data")
        
    session_id = add_session(exercise, reps, duration, confidence, timestamp)
    return {"status": "success", "session_id": session_id}

@app.delete("/api/history/{session_id}")
async def delete_workout_session(session_id: int):
    """Delete a logged workout session by ID."""
    success = delete_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "success"}

@app.delete("/api/history-clear")
async def clear_workout_history():
    """Clear all logged sessions."""
    try:
        from .db import get_db_connection
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM workout_sessions")
        conn.commit()
        conn.close()
        return {"status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats")
async def get_workout_stats():
    """Retrieve aggregated stats for dashboard graphs and metrics."""
    return get_stats()

@app.get("/squat.mp4")
async def get_demo_video():
    """Serve the squat demo video file from the project root."""
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    video_path = os.path.join(project_root, "squat.mp4")
    if os.path.exists(video_path):
        return FileResponse(video_path)
    raise HTTPException(status_code=404, detail="Demo video not found")

@app.post("/api/reset-rep-counter")
async def reset_rep_counter():
    """Rep counters are per-connection now; kept as a no-op for compatibility."""
    return {"status": "success"}

@app.get("/api/model-status")
async def get_model_status():
    """Retrieve loading status of the TensorFlow exercise classifier model."""
    global classifier
    if classifier is None:
        return {"status": "loading"}
    elif classifier == "failed":
        return {"status": "failed"}
    else:
        return {"status": "ready", "type": str(type(classifier))}

# Serializes legacy detections: the shared MediaPipe pose + sequence buffer
# are not safe under concurrent thread-pool calls
legacy_infer_lock = threading.Lock()

def _legacy_detect(legacy_detector, frame):
    with legacy_infer_lock:
        return legacy_detector.detect_exercise(frame)

@app.websocket("/ws")
async def get_stream(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket client connected")

    # Per-connection state so concurrent clients don't corrupt each other
    sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
    conn_rep_counter = ExerciseRepCounter()
    last_prediction = (None, 0.0)
    # Start at the threshold so the first full buffer predicts immediately
    frames_since_predict = CLASSIFY_EVERY_N_FRAMES

    # Track the active exercise target requested by client
    # 'auto' means dynamically count reps for the LSTM-detected exercise
    target_exercise = "auto"
    # Sticky auto-detect: the classifier flickers to None/other between
    # confident predictions, so keep counting the last detected exercise
    last_detected_exercise = None

    def run_rep_counting(landmarks_flat, exercise_name):
        nonlocal last_detected_exercise
        rep_count = 0
        phase = "neutral"
        feedback = "Get in position..."
        angle = 0.0
        active_ex = target_exercise
        if active_ex == "auto":
            if exercise_name:
                last_detected_exercise = exercise_name.lower().strip()
            if last_detected_exercise:
                active_ex = last_detected_exercise
        if active_ex in conn_rep_counter.counts:
            rep_count, phase, feedback, angle = conn_rep_counter.process_landmarks(
                landmarks_flat, active_ex)
        elif active_ex == "auto":
            feedback = "Auto-detecting exercise..."
        else:
            feedback = f"Ready for {target_exercise}..."
        return rep_count, phase, feedback, angle

    try:
        while True:
            data_raw = await websocket.receive_text()

            payload = None
            if data_raw.startswith("{"):
                try:
                    payload = json.loads(data_raw)
                except Exception:
                    payload = None

            # ---- Landmark protocol: browser runs pose detection locally ----
            if payload is not None and payload.get("type") == "landmarks":
                target_exercise = (payload.get("exercise") or "auto").lower()

                if payload.get("reset", False):
                    conn_rep_counter.reset()
                    sequence_buffer.clear()
                    last_prediction = (None, 0.0)
                    last_detected_exercise = None
                    frames_since_predict = CLASSIFY_EVERY_N_FRAMES

                seed_counts = payload.get("seed_counts")
                if isinstance(seed_counts, dict):
                    conn_rep_counter.seed(seed_counts)

                if classifier is None:
                    await websocket.send_text(json.dumps({
                        "type": "status",
                        "state": "model_loading",
                        "feedback": "AI model is initializing (loading TensorFlow). Please wait..."
                    }))
                    continue
                if classifier == "failed":
                    await websocket.send_text(json.dumps({
                        "type": "status",
                        "state": "model_failed",
                        "feedback": "AI model offline (initialization failed)"
                    }))
                    continue

                try:
                    landmarks = np.asarray(payload.get("landmarks"), dtype=np.float64)
                except (TypeError, ValueError):
                    landmarks = None
                if landmarks is None or landmarks.shape != (33, 3):
                    await websocket.send_text(json.dumps({
                        "type": "status",
                        "state": "error",
                        "feedback": "Invalid landmarks payload (expected 33x3)."
                    }))
                    continue

                try:
                    min_confidence = float(payload.get("min_confidence", 0.9))
                except (TypeError, ValueError):
                    min_confidence = 0.9
                min_confidence = min(max(min_confidence, 0.5), 0.999)

                landmarks_flat = landmarks.flatten()
                sequence_buffer.append(landmarks_flat)

                exercise_name, confidence = last_prediction
                if len(sequence_buffer) == SEQUENCE_LENGTH:
                    frames_since_predict += 1
                    if frames_since_predict >= CLASSIFY_EVERY_N_FRAMES:
                        sequence = np.array(sequence_buffer)
                        exercise_name, confidence = await asyncio.to_thread(
                            classifier.classify, sequence, min_confidence)
                        last_prediction = (exercise_name, confidence)
                        frames_since_predict = 0

                rep_count, phase, feedback, angle = run_rep_counting(
                    landmarks_flat, exercise_name)

                # In auto mode, report the sticky exercise instead of
                # flickering to "None" between confident predictions
                display_exercise = exercise_name
                if display_exercise is None and target_exercise == "auto":
                    display_exercise = last_detected_exercise

                await websocket.send_text(json.dumps({
                    "type": "analysis",
                    "exercise": display_exercise or "None",
                    "confidence": float(confidence),
                    "rep_count": rep_count,
                    "phase": phase,
                    "feedback": feedback,
                    "angle": float(angle)
                }))
                continue

            # ---- Legacy protocol: base64 JPEG frames, server-side MediaPipe ----
            frame_data = None
            if payload is not None:
                frame_data = payload.get("frame")
                target_exercise = payload.get("exercise", "auto").lower()
                if payload.get("reset", False):
                    conn_rep_counter.reset()
            elif not data_raw.startswith("{"):
                frame_data = data_raw

            if not frame_data:
                await websocket.send_text(json.dumps({"error": "No frame data received"}))
                continue

            # Remove base64 URL prefix if present
            if "," in frame_data:
                frame_data = frame_data.split(',')[1]

            # Decode frame
            try:
                frame_bytes = base64.b64decode(frame_data)
                nparr = np.frombuffer(frame_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception as e:
                await websocket.send_text(json.dumps({"error": f"Decoding error: {str(e)}"}))
                continue

            if frame is None:
                await websocket.send_text(json.dumps({"error": "Failed to decode image"}))
                continue

            legacy_detector = get_legacy_detector()

            if legacy_detector is None:
                await websocket.send_text(json.dumps({
                    "error": "AI model is initializing (loading TensorFlow). Please wait...",
                    "exercise": "Model Initializing",
                    "confidence": 0.0,
                    "rep_count": 0,
                    "phase": "neutral",
                    "feedback": "AI model is initializing (loading TensorFlow). Please wait...",
                    "angle": 0.0,
                    "landmarks": []
                }))
                continue

            if legacy_detector == "failed":
                await websocket.send_text(json.dumps({
                    "error": "Detector model failed to initialize.",
                    "exercise": "Model Offline",
                    "confidence": 0.0,
                    "rep_count": 0,
                    "phase": "neutral",
                    "feedback": "AI model offline (initialization failed)",
                    "angle": 0.0,
                    "landmarks": []
                }))
                continue

            try:
                # Run pose detection + classification off the event loop
                exercise_name, confidence, landmarks = await asyncio.to_thread(
                    _legacy_detect, legacy_detector, frame)

                rep_count = 0
                phase = "neutral"
                feedback = "Get in position..."
                angle = 0.0

                # Map standard landmarks to JSON format (nested list)
                landmarks_list = []
                if landmarks is not None:
                    # Reconstruct list of [x, y, z] tuples for the frontend
                    landmarks_list = landmarks.reshape(-1, 3).tolist()
                    rep_count, phase, feedback, angle = run_rep_counting(
                        landmarks, exercise_name)
                else:
                    feedback = "Align your body in the frame"

                # Send structured JSON response back
                response = {
                    "exercise": exercise_name or "None",
                    "confidence": float(confidence),
                    "rep_count": rep_count,
                    "phase": phase,
                    "feedback": feedback,
                    "angle": float(angle),
                    "landmarks": landmarks_list
                }
                await websocket.send_text(json.dumps(response))

            except Exception as e:
                import traceback
                traceback.print_exc()
                await websocket.send_text(json.dumps({"error": f"Inference error: {str(e)}"}))

    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as e:
        print(f"Error in WebSocket handler: {str(e)}")
        if websocket.client_state.connected:
            try:
                await websocket.send_text(json.dumps({"error": f"Server error: {str(e)}"}))
            except Exception:
                pass

# Serve compiled static files
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND_DIR = os.path.join(PROJECT_ROOT, "frontend", "dist")

if os.path.exists(FRONTEND_DIR):
    # Mount assets folder
    assets_dir = os.path.join(FRONTEND_DIR, "assets")
    if os.path.exists(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
        
    @app.get("/{rest_of_path:path}")
    async def serve_frontend(rest_of_path: str):
        file_path = os.path.join(FRONTEND_DIR, rest_of_path)
        # Serve exact file if it exists
        if rest_of_path and os.path.isfile(file_path):
            return FileResponse(file_path)
        # Otherwise, fall back to index.html for Single Page App routing
        index_path = os.path.join(FRONTEND_DIR, "index.html")
        if os.path.exists(index_path):
            return FileResponse(index_path)
        return HTMLResponse("Frontend index.html not built yet. Please run build scripts.")
else:
    @app.get("/")
    async def home_fallback():
        return HTMLResponse("""
        <html>
            <head><title>Gym Buddy API</title></head>
            <body style="font-family: sans-serif; padding: 40px; background: #0f172a; color: #f8fafc;">
                <h1>Gym Buddy API is Running</h1>
                <p>FastAPI backend is active. To use the full app, build the React frontend in the <code>frontend</code> folder.</p>
                <p>APIs: <a href="/docs" style="color: #38bdf8;">Swagger UI Docs</a></p>
            </body>
        </html>
        """)
