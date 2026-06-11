import React, { useState, useEffect, useRef } from 'react';
import { Camera, Play, Square, Volume2, VolumeX, RefreshCw, AlertCircle, Award, CheckCircle2 } from 'lucide-react';

export default function Workout({ exercises, onWorkoutSaved, voiceCoach, setVoiceCoach }) {
  const [selectedExercise, setSelectedExercise] = useState('auto');
  const [cameraMode, setCameraMode] = useState('webcam'); // 'webcam' or 'demo'
  const [isActive, setIsActive] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  
  // Real-time tracking state
  const [repCount, setRepCount] = useState(0);
  const [phase, setPhase] = useState('neutral');
  const [feedback, setFeedback] = useState('Get ready...');
  const [currentExercise, setCurrentExercise] = useState('None');
  const [confidence, setConfidence] = useState(0.0);
  const [jointAngle, setJointAngle] = useState(0.0);
  const [duration, setDuration] = useState(0);

  // References
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const hiddenCanvasRef = useRef(null);
  const wsRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  
  // Ref values for real-time comparison to avoid state closures in rendering loops
  const activeRef = useRef(false);
  const targetExerciseRef = useRef('auto');
  const lastRepCount = useRef(0);
  const lastFeedback = useRef('');
  const lastSpeakTime = useRef(0);

  // Speak helper for voice coach
  const speak = (text) => {
    if (!voiceCoach || !('speechSynthesis' in window)) return;
    
    // Throttling speech slightly to prevent overlap
    const now = Date.now();
    if (now - lastSpeakTime.current < 1500 && isNaN(text)) return; 
    
    window.speechSynthesis.cancel(); // cancel current speaking
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 1.1;
    utterance.volume = 0.9;
    window.speechSynthesis.speak(utterance);
    lastSpeakTime.current = now;
  };

  // Keep refs in sync
  useEffect(() => {
    activeRef.current = isActive;
  }, [isActive]);

  useEffect(() => {
    targetExerciseRef.current = selectedExercise;
  }, [selectedExercise]);

  // Handle timer
  useEffect(() => {
    if (isActive) {
      setDuration(0);
      timerRef.current = setInterval(() => {
        setDuration(prev => prev + 1);
      }, 1000);
    } else {
      if (timerRef.current) clearInterval(timerRef.current);
    }
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [isActive]);

  // Clean up on unmount
  useEffect(() => {
    return () => {
      stopSession();
    };
  }, []);

  const startSession = async () => {
    setErrorMsg('');
    setIsConnecting(true);
    setRepCount(0);
    lastRepCount.current = 0;
    lastFeedback.current = '';
    setFeedback('Connecting to model server...');

    try {
      // 1. Setup Video Input
      if (cameraMode === 'webcam') {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { width: 640, height: 480, facingMode: 'user' }
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.muted = true;
          await videoRef.current.play();
        }
      } else {
        // Demo mode
        if (videoRef.current) {
          videoRef.current.srcObject = null;
          videoRef.current.src = '/squat.mp4';
          videoRef.current.loop = true;
          videoRef.current.muted = true;
          await videoRef.current.play();
        }
      }

      // 2. Setup WebSocket Connection
      const loc = window.location;
      const wsProtocol = loc.protocol === 'https:' ? 'wss:' : 'ws:';
      const wsHost = loc.host;
      const wsUrl = `${wsProtocol}//${wsHost}/ws`;
      
      const ws = new WebSocket(wsUrl);
      wsRef.current = ws;

      ws.onopen = () => {
        setIsConnecting(false);
        setIsActive(true);
        setFeedback('Server connected. Start moving!');
        speak('Server connected. Let\'s begin.');
        
        // Start streaming frames
        startFrameStream();
      };

      ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          
          if (data.error) {
            setErrorMsg(data.error);
            return;
          }

          // Update tracking details
          setRepCount(data.rep_count);
          setPhase(data.phase);
          setFeedback(data.feedback);
          setCurrentExercise(data.exercise);
          setConfidence(data.confidence);
          setJointAngle(data.angle);

          // Audio triggers
          if (data.rep_count > lastRepCount.current) {
            lastRepCount.current = data.rep_count;
            speak(data.rep_count.toString());
          } else if (data.feedback && data.feedback !== lastFeedback.current) {
            // Speak descriptive form instructions
            if (
              data.feedback.includes("lower") || 
              data.feedback.includes("depth") || 
              data.feedback.includes("Lockout") || 
              data.feedback.includes("straight") ||
              data.feedback.includes("extend")
            ) {
              lastFeedback.current = data.feedback;
              speak(data.feedback);
            }
          }

          // Draw skeleton connection landmarks
          if (canvasRef.current && videoRef.current) {
            const ctx = canvasRef.current.getContext('2d');
            const width = canvasRef.current.width;
            const height = canvasRef.current.height;
            drawSkeleton(data.landmarks, ctx, width, height);
          }
        } catch (err) {
          console.error("Failed to parse websocket message", err);
        }
      };

      ws.onerror = (err) => {
        console.error("WebSocket error:", err);
        setErrorMsg('Connection to backend lost.');
        stopSession();
      };

      ws.onclose = () => {
        setIsConnecting(false);
        setIsActive(false);
        console.log("WebSocket closed");
      };

    } catch (err) {
      console.error("Failed to start session:", err);
      setErrorMsg(`Error starting camera: ${err.message}. Please check permissions.`);
      setIsConnecting(false);
      stopSession();
    }
  };

  const stopSession = () => {
    setIsActive(false);
    setIsConnecting(false);

    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
      videoRef.current.src = '';
    }

    // Clear skeleton canvas
    if (canvasRef.current) {
      const ctx = canvasRef.current.getContext('2d');
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
    }
  };

  const saveSession = async () => {
    stopSession();
    const finalExercise = selectedExercise === 'auto' ? currentExercise : selectedExercise;
    
    if (finalExercise === 'None' || finalExercise === 'Model Offline' || repCount === 0) {
      alert("No repetitions completed or exercise not recognized. Session not saved.");
      return;
    }

    try {
      const response = await fetch('/api/history', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          exercise: finalExercise,
          reps: repCount,
          duration: duration,
          confidence: confidence
        })
      });
      const result = await response.json();
      if (result.status === 'success') {
        speak(`Workout saved! ${repCount} reps of ${finalExercise} recorded.`);
        onWorkoutSaved();
      }
    } catch (err) {
      console.error("Error saving workout session:", err);
      alert("Failed to save session to history database.");
    }
  };

  const startFrameStream = () => {
    const hiddenCanvas = hiddenCanvasRef.current;
    if (!hiddenCanvas) return;
    const ctx = hiddenCanvas.getContext('2d');
    
    const sendFrame = () => {
      if (!activeRef.current || !wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) return;
      
      const video = videoRef.current;
      if (video && video.readyState === video.HAVE_ENOUGH_DATA) {
        // Draw video frame to hidden canvas
        ctx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
        
        // Encode frame to base64 jpeg
        const frameData = hiddenCanvas.toDataURL('image/jpeg', 0.55);
        
        // Construct payload
        const payload = {
          frame: frameData,
          exercise: targetExerciseRef.current,
          reset: false
        };
        
        wsRef.current.send(jsonStringifySafe(payload));
      }
      
      // Throttle to roughly 10 frames per second to be kind to the TensorFlow model server
      setTimeout(() => {
        if (activeRef.current) {
          requestAnimationFrame(sendFrame);
        }
      }, 100);
    };

    requestAnimationFrame(sendFrame);
  };

  // Safe JSON utility
  const jsonStringifySafe = (obj) => {
    try {
      return JSON.stringify(obj);
    } catch (e) {
      return '';
    }
  };

  const drawSkeleton = (landmarks, ctx, width, height) => {
    ctx.clearRect(0, 0, width, height);
    if (!landmarks || landmarks.length === 0) return;

    const scaleX = (x) => (1 - x) * width; // Flip x horizontally because the video displays mirrored
    const scaleY = (y) => y * height;

    const connections = [
      [11, 12], // shoulders
      [11, 13], [13, 15], // left arm
      [12, 14], [14, 16], // right arm
      [11, 23], [12, 24], [23, 24], // torso
      [23, 25], [25, 27], // left leg
      [24, 26], [26, 28]  // right leg
    ];

    // Connect joints with glowing cyan tubes
    ctx.strokeStyle = '#00f0ff';
    ctx.lineWidth = 4;
    ctx.shadowColor = '#00f0ff';
    ctx.shadowBlur = 8;
    ctx.lineCap = 'round';

    connections.forEach(([i1, i2]) => {
      const p1 = landmarks[i1];
      const p2 = landmarks[i2];
      if (p1 && p2) {
        ctx.beginPath();
        ctx.moveTo(scaleX(p1[0]), scaleY(p1[1]));
        ctx.lineTo(scaleX(p2[0]), scaleY(p2[1]));
        ctx.stroke();
      }
    });

    // Draw glowing neon lime nodes at key anatomical locations
    ctx.fillStyle = '#c3f53c';
    ctx.shadowColor = '#c3f53c';
    ctx.shadowBlur = 12;

    const jointsToDraw = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
    jointsToDraw.forEach((idx) => {
      const p = landmarks[idx];
      if (p) {
        ctx.beginPath();
        ctx.arc(scaleX(p[0]), scaleY(p[1]), 6, 0, 2 * Math.PI);
        ctx.fill();
        
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 2;
        ctx.shadowBlur = 0;
        ctx.beginPath();
        ctx.arc(scaleX(p[0]), scaleY(p[1]), 6, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.shadowBlur = 12;
        ctx.shadowColor = '#c3f53c';
      }
    });
    ctx.shadowBlur = 0;
  };

  // Calculate joint depth gauge percentage
  const getGaugePercentage = () => {
    if (!isActive || jointAngle === 0) return 0;
    const ex = selectedExercise === 'auto' ? currentExercise.toLowerCase() : selectedExercise.toLowerCase();
    
    if (ex.includes('squat')) {
      // Squat angle ranges from ~170 (standing) to ~80 (full deep squat)
      const val = ((170 - jointAngle) / (170 - 90)) * 100;
      return Math.min(Math.max(val, 0), 100);
    } else if (ex.includes('push-up') || ex.includes('dip')) {
      // Elbow angle ranges from ~160 (arms extended) to ~75 (deep pushup)
      const val = ((160 - jointAngle) / (160 - 80)) * 100;
      return Math.min(Math.max(val, 0), 100);
    } else if (ex.includes('pull-up')) {
      // Elbow angle ranges from ~160 (arms extended/hang) to ~70 (arms bent/pulled)
      const val = ((160 - jointAngle) / (160 - 70)) * 100;
      return Math.min(Math.max(val, 0), 100);
    } else if (ex.includes('deadlift')) {
      // Hip angle ranges from ~165 (standing) to ~95 (hinged)
      const val = ((165 - jointAngle) / (165 - 100)) * 100;
      return Math.min(Math.max(val, 0), 100);
    } else if (ex.includes('pushdown')) {
      // Triceps pushdown starts bent (~80) and extends fully (~155)
      const val = ((jointAngle - 80) / (155 - 80)) * 100;
      return Math.min(Math.max(val, 0), 100);
    }
    return 0;
  };

  const formatTimer = (sec) => {
    const mins = Math.floor(sec / 60);
    const secs = sec % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div>
      <div className="header-section">
        <div>
          <h1>Workout Session</h1>
          <p className="subtitle">Choose your routine, prepare your camera, and start logging reps!</p>
        </div>
        
        <button 
          className="btn btn-secondary" 
          onClick={() => setVoiceCoach(!voiceCoach)}
          style={{ gap: '8px' }}
        >
          {voiceCoach ? (
            <>
              <Volume2 size={18} color="var(--accent-primary)" />
              <span>Voice Coach: ON</span>
            </>
          ) : (
            <>
              <VolumeX size={18} />
              <span>Voice Coach: OFF</span>
            </>
          )}
        </button>
      </div>

      <div className="workout-view-grid">
        {/* Left Column: Video stream panel */}
        <div>
          <div className="glass-panel" style={{ padding: '16px', marginBottom: '24px' }}>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '16px' }}>
              <div>
                <label className="form-label">Target Exercise</label>
                <select 
                  className="form-select" 
                  value={selectedExercise} 
                  onChange={(e) => setSelectedExercise(e.target.value)}
                  disabled={isActive}
                >
                  <option value="auto">Auto-Detect Exercise</option>
                  <option value="squats">Squats</option>
                  <option value="push-ups">Push-Ups</option>
                  <option value="pull-ups">Pull-Ups</option>
                  <option value="triceps-dips">Triceps Dips</option>
                  <option value="deadlift">Deadlift</option>
                  <option value="triceps-pushdown">Triceps Pushdown</option>
                </select>
              </div>
              
              <div>
                <label className="form-label">Video Input Type</label>
                <select 
                  className="form-select" 
                  value={cameraMode} 
                  onChange={(e) => setCameraMode(e.target.value)}
                  disabled={isActive}
                >
                  <option value="webcam">Webcam (Real-Time Camera)</option>
                  <option value="demo">Demo Video (Pre-recorded Squats)</option>
                </select>
              </div>
            </div>

            {errorMsg && (
              <div 
                style={{ 
                  background: 'rgba(239, 68, 68, 0.15)', 
                  border: '1px solid rgba(239, 68, 68, 0.3)', 
                  color: 'var(--danger)', 
                  padding: '12px', 
                  borderRadius: '8px', 
                  marginBottom: '16px',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  fontSize: '14px'
                }}
              >
                <AlertCircle size={16} />
                <span>{errorMsg}</span>
              </div>
            )}

            {/* Video Container */}
            <div className={`video-container ${isActive && phase === 'warning' ? 'flash-warning' : ''}`}>
              <video 
                ref={videoRef}
                className="video-element"
                playsInline
                style={{ transform: 'scaleX(-1)' }} // Mirror the video preview
              />
              <canvas 
                ref={canvasRef} 
                className="overlay-canvas"
                width={640}
                height={480}
              />
              
              {/* Overlay elements when not active */}
              {!isActive && !isConnecting && (
                <div 
                  style={{ 
                    position: 'absolute', 
                    top: 0, left: 0, width: '100%', height: '100%', 
                    background: 'rgba(6, 9, 19, 0.8)', 
                    display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                    gap: '16px', zIndex: 20
                  }}
                >
                  <Camera size={48} style={{ opacity: 0.5, color: 'var(--accent-primary)' }} />
                  <p style={{ color: 'var(--text-muted)', fontSize: '15px' }}>
                    {cameraMode === 'webcam' ? 'Allow webcam access to count repetitions' : 'Test system pipeline with demo squats video'}
                  </p>
                  <button className="btn btn-primary" onClick={startSession}>
                    <Play size={16} fill="#000" />
                    Start Session
                  </button>
                </div>
              )}

              {isConnecting && (
                <div 
                  style={{ 
                    position: 'absolute', 
                    top: 0, left: 0, width: '100%', height: '100%', 
                    background: 'rgba(6, 9, 19, 0.8)', 
                    display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
                    gap: '16px', zIndex: 20
                  }}
                >
                  <RefreshCw size={36} className="animate-pulse-record" style={{ color: 'var(--accent-primary)' }} />
                  <p style={{ color: 'var(--accent-primary)', fontWeight: '600' }}>Initializing Pipeline...</p>
                </div>
              )}
            </div>

            {/* Controls */}
            {isActive && (
              <div style={{ display: 'flex', gap: '16px', marginTop: '16px' }}>
                <button className="btn btn-danger" style={{ flex: 1 }} onClick={stopSession}>
                  <Square size={16} fill="var(--danger)" />
                  Stop Session
                </button>
                <button className="btn btn-primary" style={{ flex: 1 }} onClick={saveSession} disabled={repCount === 0}>
                  <CheckCircle2 size={16} />
                  Save Workout ({repCount} Reps)
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Tracking HUD HUD */}
        <div className="hud-panel">
          {/* Big Rep counter */}
          <div className="glass-panel rep-counter-big">
            <div className="rep-number">{repCount}</div>
            <div className="rep-label">Repetitions</div>
            
            {/* Phase tracker */}
            <div style={{ display: 'flex', justifyContent: 'center', gap: '12px', marginTop: '16px' }}>
              <span className={`tag ${phase === 'down' ? 'tag-pushups' : 'tag-squats'}`} style={{ padding: '6px 12px', fontSize: '13px' }}>
                Phase: {phase.toUpperCase()}
              </span>
              <span className="tag tag-dips" style={{ padding: '6px 12px', fontSize: '13px' }}>
                Time: {formatTimer(duration)}
              </span>
            </div>
          </div>

          {/* Form Feedback Banner */}
          <div className={`glass-panel feedback-banner ${phase === 'down' ? 'down' : phase === 'up' ? 'up' : 'neutral'}`}>
            <div style={{ fontSize: '13px', textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: '4px', fontWeight: '600' }}>
              Live Coaching
            </div>
            <div>{feedback}</div>
          </div>

          {/* Motion Depth Gauge */}
          <div className="glass-panel" style={{ padding: '20px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '14px', fontWeight: '700', marginBottom: '8px' }}>
              <span>ROM Depth Gauge</span>
              <span style={{ color: 'var(--accent-primary)' }}>{Math.round(getGaugePercentage())}%</span>
            </div>
            <div className="gauge-container">
              <div className="gauge-bar" style={{ width: `${getGaugePercentage()}%` }} />
            </div>
            
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: 'var(--text-muted)', marginTop: '8px' }}>
              <span>Joint Angle: {Math.round(jointAngle)}°</span>
              <span>Target ROM: 90°</span>
            </div>
          </div>

          {/* Exercise Prediction Stats */}
          <div className="glass-panel" style={{ padding: '20px' }}>
            <h3 style={{ fontSize: '16px', fontWeight: '700', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Award size={18} color="var(--accent-primary)" />
              Model Classification
            </h3>
            
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px', fontSize: '14px' }}>
              <span style={{ color: 'var(--text-muted)' }}>Detected Exercise:</span>
              <span style={{ fontWeight: '700', color: 'var(--accent-secondary)' }}>{currentExercise}</span>
            </div>
            
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '14px' }}>
              <span style={{ color: 'var(--text-muted)' }}>Prediction Confidence:</span>
              <span style={{ fontWeight: '700' }}>{Math.round(confidence * 100)}%</span>
            </div>

            {selectedExercise !== 'auto' && (
              <div 
                style={{ 
                  marginTop: '12px', 
                  fontSize: '12px', 
                  color: 'var(--accent-primary)', 
                  borderTop: '1px solid var(--panel-border)', 
                  paddingTop: '8px',
                  textAlign: 'center'
                }}
              >
                Locked target: <strong>{selectedExercise}</strong>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Hidden elements for capturing frames */}
      <canvas ref={hiddenCanvasRef} width={320} height={240} style={{ display: 'none' }} />
    </div>
  );
}
