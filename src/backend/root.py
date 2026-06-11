from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import io
import cv2
import json
import numpy as np
import os
import base64
import threading

from .db import init_db, add_session, get_sessions, delete_session, get_stats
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

detector = None
rep_counter = ExerciseRepCounter()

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

def load_detector_bg():
    global detector
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        encoder_path = os.path.join(project_root, 'label_encoder.npy')
        model_path = os.path.join(project_root, 'exercise_model.h5')
        
        if not os.path.exists(encoder_path) or not os.path.exists(model_path):
            print("Model files not found. Detector will be offline.")
            detector = "failed"
            return
            
        from src.tools.data_preprocessing import LabelEncoder
        from src.exercise_detector import ExerciseDetector
        
        label_encoder = LabelEncoder()
        label_encoder.classes_ = np.load(encoder_path, allow_pickle=True)
        detector = ExerciseDetector(model_path, label_encoder)
        print("TensorFlow model loaded successfully in background thread.")
    except Exception as e:
        print(f"Error loading model in background: {str(e)}")
        detector = "failed"

@app.on_event("startup")
async def startup_event():
    try:
        # Initialize SQLite database
        init_db()
        print("Database initialized. Starting background model load...")
        
        # Start background thread to load TensorFlow
        thread = threading.Thread(target=load_detector_bg)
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
    """Reset the live repetition counts."""
    rep_counter.reset()
    return {"status": "success"}

@app.get("/api/model-status")
async def get_model_status():
    """Retrieve loading status of the TensorFlow exercise detector model."""
    global detector
    if detector is None:
        return {"status": "loading"}
    elif detector == "failed":
        return {"status": "failed"}
    else:
        return {"status": "ready", "type": str(type(detector))}

@app.websocket("/ws")
async def get_stream(websocket: WebSocket):
    await websocket.accept()
    print("WebSocket client connected")
    
    # Track the active exercise target requested by client
    # 'auto' means dynamically count reps for the LSTM-detected exercise
    target_exercise = "auto"
    
    try:
        while True:
            data_raw = await websocket.receive_text()
            
            # Check if payload is JSON (new protocol) or raw base64 frame (old protocol)
            frame_data = None
            if data_raw.startswith("{"):
                try:
                    payload = json.loads(data_raw)
                    frame_data = payload.get("frame")
                    target_exercise = payload.get("exercise", "auto").lower()
                    
                    if payload.get("reset", False):
                        rep_counter.reset()
                except Exception:
                    # Fallback to treat raw JSON string parsing errors
                    pass
            else:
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

            if detector is None:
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

            if detector == "failed":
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
                # Perform exercise classification and extract landmarks
                exercise_name, confidence, landmarks = detector.detect_exercise(frame)
                
                # Perform rep counting using the landmarks
                rep_count = 0
                phase = "neutral"
                feedback = "Get in position..."
                angle = 0.0
                
                # Map standard landmarks to JSON format (nested list)
                landmarks_list = []
                if landmarks is not None:
                    # Reconstruct list of [x, y, z] tuples for the frontend
                    landmarks_list = landmarks.reshape(-1, 3).tolist()
                    
                    # Determine active exercise target
                    active_ex = target_exercise
                    if active_ex == "auto" and exercise_name:
                        active_ex = exercise_name.lower().strip()
                        
                    # Process repetition counting if a valid active exercise is identified
                    if active_ex in rep_counter.counts:
                        rep_count, phase, feedback, angle = rep_counter.process_landmarks(landmarks, active_ex)
                    elif active_ex == "auto":
                        feedback = "Auto-detecting exercise..."
                    else:
                        feedback = f"Ready for {target_exercise}..."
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
