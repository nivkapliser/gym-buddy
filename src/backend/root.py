from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
import io
import cv2
import numpy as np
from ..exercise_detector import ExerciseDetector
from ..tools.data_preprocessing import LabelEncoder
import os
import base64

app = FastAPI()

# Exercise detector instance (will be initialized on startup)
detector = None

# HTML page with webcam access and client-side code to capture frames
# will be more complex implementation in the future
html_content = """
<html>
<head>
  <title>Exercise Detection</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 20px; }
    .container { max-width: 800px; margin: 0 auto; }
    #exercise { color: #333; }
    .error { color: red; }
    #videoCanvas { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Exercise Detection</h1>
    <video id="video" width="640" height="480" autoplay></video>
    <canvas id="videoCanvas" width="640" height="480"></canvas>
    <h2 id="exercise">Waiting for exercise detection...</h2>
    <div id="error" class="error"></div>
  </div>
  <script>
    const video = document.getElementById('video');
    const canvas = document.getElementById('videoCanvas');
    const ctx = canvas.getContext('2d');
    const exercise = document.getElementById('exercise');
    const error = document.getElementById('error');
    let ws = null;
    let frameCount = 0;

    function connectWebSocket() {
      ws = new WebSocket('ws://localhost:8000/ws');
      
      ws.onopen = () => {
        error.textContent = '';
        exercise.textContent = 'Connected. Waiting for exercise detection...';
        startFrameCapture();
      };

      ws.onmessage = (event) => {
        exercise.textContent = event.data;
      };

      ws.onerror = (event) => {
        error.textContent = 'Connection error. Please refresh the page.';
      };

      ws.onclose = () => {
        error.textContent = 'Connection closed. Please refresh the page.';
      };
    }

    function startFrameCapture() {
      // Draw video frame to canvas
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      
      // Send every 3rd frame
      if (frameCount % 3 === 0) {
        const frame = canvas.toDataURL('image/jpeg', 0.8);
        ws.send(frame);
      }
      
      frameCount++;
      requestAnimationFrame(startFrameCapture);
    }

    navigator.mediaDevices.getUserMedia({ video: true })
      .then((stream) => {
        video.srcObject = stream;
        connectWebSocket();
      })
      .catch((err) => {
        error.textContent = 'Error accessing webcam: ' + err.message;
      });
  </script>
</body>
</html>
"""

# Startup event: load the label encoder and exercise detection model
@app.on_event("startup")
async def startup_event():
    global detector
    try:
        # Check if model files exist
        if not os.path.exists('label_encoder.npy'):
            raise FileNotFoundError("label_encoder.npy not found")
        if not os.path.exists('exercise_model.h5'):
            raise FileNotFoundError("exercise_model.h5 not found")
            
        # Load the label encoder and model
        label_encoder = LabelEncoder()
        label_encoder.classes_ = np.load('label_encoder.npy')
        detector = ExerciseDetector('exercise_model.h5', label_encoder)
    except Exception as e:
        print(f"Error initializing model: {str(e)}")
        raise

# Serve the HTML page
@app.get("/", response_class=HTMLResponse)
async def get_home():
    return html_content

@app.websocket("/ws")
async def get_stream(websocket: WebSocket):
    # Accept (init) the WebSocket connection
    await websocket.accept()
    try:
        while True:
            # Receive frame data from client
            frame_data = await websocket.receive_text()
            
            # Remove the data URL prefix
            frame_data = frame_data.split(',')[1]
            
            # Decode base64 image data
            frame_bytes = base64.b64decode(frame_data) # Convert text base data to binary base data
            nparr = np.frombuffer(frame_bytes, np.uint8) # Convert to numpy array with image standard format (uint8 for RGB)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR) # Decode the image
            
            if frame is None:
                await websocket.send_text("Error: Failed to decode frame")
                continue

            try:
                exercise_name, confidence = detector.detect_exercise(frame)
                if exercise_name and confidence > 0.98: # Only send if confidence is high (becouse of the model sensitivity)
                    text = f"{exercise_name} ({confidence:.2f})"
                    await websocket.send_text(text)
            except Exception as e:
                await websocket.send_text(f"Error processing frame: {str(e)}")
                continue

    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Error in WebSocket handler: {str(e)}")
        if websocket.client_state.connected:
            await websocket.send_text(f"Server error: {str(e)}")

# if __name__ == "__main__":
