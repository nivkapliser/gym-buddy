import React, { useState, useEffect, useLayoutEffect, useRef, useCallback } from 'react';
import { Camera, Play, Square, Volume2, VolumeX, RefreshCw, AlertCircle, Award, CheckCircle2, WifiOff } from 'lucide-react';
import usePoseLandmarker from '../hooks/usePoseLandmarker';
import useWorkoutSocket from '../hooks/useWorkoutSocket';
import drawSkeleton from '../utils/drawSkeleton';

// The LSTM classifier was trained on ~10 fps sequences; the skeleton still
// draws at full camera FPS, only the WebSocket sends are throttled.
const SEND_INTERVAL_MS = 100;

const readMinConfidence = () => {
  const stored = parseInt(localStorage.getItem('gb_min_confidence'), 10);
  return Number.isFinite(stored) ? Math.min(Math.max(stored, 50), 99) / 100 : 0.9;
};

const INITIAL_TRACKING = {
  repCount: 0,
  phase: 'neutral',
  feedback: 'Get ready...',
  exercise: 'None',
  confidencePct: 0,
};

export default function Workout({ exercises, onWorkoutSaved, voiceCoach, setVoiceCoach, onUnsavedChange }) {
  const [selectedExercise, setSelectedExercise] = useState('auto');
  const [cameraMode, setCameraMode] = useState('webcam'); // 'webcam' or 'demo'
  const [isActive, setIsActive] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [duration, setDuration] = useState(0);
  const [saved, setSaved] = useState(true);

  // Consolidated tracking state — only updates when a value actually changes,
  // so steady-state holds don't re-render the component 10x/sec
  const [tracking, setTracking] = useState(INITIAL_TRACKING);

  const { status: poseStatus, detectForVideo, retryLoad } = usePoseLandmarker();

  // References
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const rafRef = useRef(null);

  // Ref values for the rAF loop and message handler (avoid stale closures)
  const activeRef = useRef(false);
  const targetExerciseRef = useRef('auto');
  const detectedExerciseRef = useRef('None');
  const minConfidenceRef = useRef(0.9);
  const repCountRef = useRef(0);
  const lastRepCount = useRef(0);
  const lastFeedback = useRef('');
  const lastSpeakTime = useRef(0);
  const lastSendTime = useRef(0);
  const needSeedRef = useRef(false);

  // ROM gauge is updated imperatively (it changes on every message)
  const gaugeBarRef = useRef(null);
  const gaugePctRef = useRef(null);
  const angleTextRef = useRef(null);
  const lastGaugeRef = useRef({ pct: 0, angle: 0 });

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

  const activeExerciseKey = () => {
    const target = targetExerciseRef.current;
    if (target !== 'auto') return target;
    return detectedExerciseRef.current.toLowerCase().trim();
  };

  const computeGaugePct = (angle) => {
    if (!activeRef.current || !angle) return 0;
    const ex = activeExerciseKey();

    let val;
    if (ex.includes('squat')) {
      // Squat angle ranges from ~170 (standing) to ~80 (full deep squat)
      val = ((170 - angle) / (170 - 90)) * 100;
    } else if (ex.includes('push-up') || ex.includes('dip')) {
      // Elbow angle ranges from ~160 (arms extended) to ~75 (deep pushup)
      val = ((160 - angle) / (160 - 80)) * 100;
    } else if (ex.includes('pull-up')) {
      // Elbow angle ranges from ~160 (arms extended/hang) to ~70 (arms bent/pulled)
      val = ((160 - angle) / (160 - 70)) * 100;
    } else if (ex.includes('deadlift')) {
      // Hip angle ranges from ~165 (standing) to ~95 (hinged)
      val = ((165 - angle) / (165 - 100)) * 100;
    } else if (ex.includes('pushdown')) {
      // Triceps pushdown starts bent (~80) and extends fully (~155)
      val = ((angle - 80) / (155 - 80)) * 100;
    } else {
      return 0;
    }
    return Math.min(Math.max(val, 0), 100);
  };

  const updateGauge = (angle) => {
    const pct = computeGaugePct(angle);
    lastGaugeRef.current = { pct, angle };
    if (gaugeBarRef.current) gaugeBarRef.current.style.width = `${pct}%`;
    if (gaugePctRef.current) gaugePctRef.current.textContent = `${Math.round(pct)}%`;
    if (angleTextRef.current) angleTextRef.current.textContent = `Joint Angle: ${Math.round(angle)}°`;
  };

  // Re-renders reset the gauge DOM to its JSX defaults; reapply the last values
  useLayoutEffect(() => {
    const { pct, angle } = lastGaugeRef.current;
    if (gaugeBarRef.current) gaugeBarRef.current.style.width = `${pct}%`;
    if (gaugePctRef.current) gaugePctRef.current.textContent = `${Math.round(pct)}%`;
    if (angleTextRef.current) angleTextRef.current.textContent = `Joint Angle: ${Math.round(angle)}°`;
  });

  const handleSocketMessage = useCallback((event) => {
    let data;
    try {
      data = JSON.parse(event.data);
    } catch {
      return;
    }

    if (data.type === 'status') {
      if (data.state === 'model_loading') {
        setTracking(prev => prev.feedback === data.feedback ? prev : {
          ...prev, exercise: 'Model Initializing', feedback: data.feedback
        });
      } else if (data.state === 'model_failed') {
        setErrorMsg('The AI model failed to initialize on the server.');
        setTracking(prev => ({ ...prev, exercise: 'Model Offline', feedback: data.feedback }));
      } else if (data.state === 'error') {
        console.error('Server error:', data.feedback);
      }
      return;
    }

    if (data.error) {
      setErrorMsg(data.error);
      return;
    }
    if (data.type !== 'analysis') return;

    detectedExerciseRef.current = data.exercise || 'None';
    repCountRef.current = data.rep_count;

    // High-frequency value: update the gauge DOM directly, no re-render
    updateGauge(data.angle);

    // Low-frequency values: bail out of the state update when nothing changed
    const confidencePct = Math.round((data.confidence || 0) * 100);
    setTracking(prev => {
      if (
        prev.repCount === data.rep_count &&
        prev.phase === data.phase &&
        prev.feedback === data.feedback &&
        prev.exercise === detectedExerciseRef.current &&
        prev.confidencePct === confidencePct
      ) return prev;
      return {
        repCount: data.rep_count,
        phase: data.phase,
        feedback: data.feedback,
        exercise: detectedExerciseRef.current,
        confidencePct,
      };
    });

    // Audio triggers
    if (data.rep_count > lastRepCount.current) {
      lastRepCount.current = data.rep_count;
      setSaved(false);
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
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [voiceCoach]);

  const handleConnected = useCallback((isReconnect) => {
    setIsConnecting(false);
    setIsActive(true);
    activeRef.current = true;
    if (isReconnect) {
      // Server-side state is fresh on a new connection; reseed the rep count
      needSeedRef.current = repCountRef.current > 0;
      setTracking(prev => ({ ...prev, feedback: 'Reconnected — resuming session.' }));
      speak('Reconnected.');
    } else {
      setTracking(prev => ({ ...prev, feedback: 'Server connected. Start moving!' }));
      speak('Server connected. Let\'s begin.');
      startPoseLoop();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [voiceCoach]);

  const handleConnectError = useCallback(() => {
    setErrorMsg('Could not reach the backend server. Is it running?');
    stopSession();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const { connState, attempt, connect, disconnect, retry, send } = useWorkoutSocket({
    onMessage: handleSocketMessage,
    onConnected: handleConnected,
    onConnectError: handleConnectError,
  });

  function startPoseLoop() {
    cancelAnimationFrame(rafRef.current);
    let lastTs = -1;

    const loop = () => {
      if (!activeRef.current) return;
      const video = videoRef.current;

      if (video && video.readyState >= 2 && !video.paused) {
        // detectForVideo requires strictly increasing timestamps
        let ts = performance.now();
        if (ts <= lastTs) ts = lastTs + 0.001;
        lastTs = ts;

        let result = null;
        try {
          result = detectForVideo(video, ts);
        } catch (err) {
          console.error('Pose detection error:', err);
        }
        const landmarks = result?.landmarks?.[0];

        // Draw the skeleton locally at full FPS — zero round-trip latency
        const canvas = canvasRef.current;
        if (canvas) {
          drawSkeleton(landmarks, canvas.getContext('2d'), canvas.width, canvas.height);
        }

        // Throttled landmark send to the rep/classification server
        const now = performance.now();
        if (landmarks && now - lastSendTime.current >= SEND_INTERVAL_MS) {
          const payload = {
            type: 'landmarks',
            landmarks: landmarks.map(p => [
              Math.round(p.x * 10000) / 10000,
              Math.round(p.y * 10000) / 10000,
              Math.round(p.z * 10000) / 10000,
            ]),
            exercise: targetExerciseRef.current,
            min_confidence: minConfidenceRef.current,
            reset: false,
          };
          if (needSeedRef.current) {
            const key = activeExerciseKey();
            if (key && key !== 'auto' && key !== 'none') {
              payload.seed_counts = { [key]: repCountRef.current };
            }
          }
          if (send(payload)) {
            lastSendTime.current = now;
            needSeedRef.current = false;
          }
        }
      }
      rafRef.current = requestAnimationFrame(loop);
    };

    rafRef.current = requestAnimationFrame(loop);
  }

  const startSession = async () => {
    setErrorMsg('');
    setIsConnecting(true);
    setTracking(INITIAL_TRACKING);
    setDuration(0);
    setSaved(true);
    repCountRef.current = 0;
    lastRepCount.current = 0;
    lastFeedback.current = '';
    needSeedRef.current = false;
    lastSendTime.current = 0;
    minConfidenceRef.current = readMinConfidence();
    updateGauge(0);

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

      // 2. Connect to the rep-counting server (auto-reconnects on drops)
      connect();
    } catch (err) {
      console.error("Failed to start session:", err);
      setErrorMsg(`Error starting camera: ${err.message}. Please check permissions.`);
      setIsConnecting(false);
      stopSession();
    }
  };

  function stopSession() {
    activeRef.current = false;
    setIsActive(false);
    setIsConnecting(false);

    cancelAnimationFrame(rafRef.current);
    disconnect();

    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel();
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
  }

  // Clean up on unmount
  useEffect(() => {
    return () => {
      stopSession();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Unsaved-session guard: warn before the page unloads, and tell the app
  // shell so tab switches can be confirmed too
  const hasUnsavedWork = tracking.repCount > 0 && !saved;

  useEffect(() => {
    onUnsavedChange?.(hasUnsavedWork);
    return () => onUnsavedChange?.(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasUnsavedWork]);

  useEffect(() => {
    if (!hasUnsavedWork) return;
    const handler = (e) => {
      e.preventDefault();
      e.returnValue = '';
    };
    window.addEventListener('beforeunload', handler);
    return () => window.removeEventListener('beforeunload', handler);
  }, [hasUnsavedWork]);

  const saveSession = async () => {
    stopSession();
    const finalExercise = selectedExercise === 'auto' ? tracking.exercise : selectedExercise;

    if (finalExercise === 'None' || finalExercise === 'Model Offline' || tracking.repCount === 0) {
      alert("No repetitions completed or exercise not recognized. Session not saved.");
      return;
    }

    try {
      const response = await fetch('/api/history', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          exercise: finalExercise,
          reps: tracking.repCount,
          duration: duration,
          confidence: tracking.confidencePct / 100
        })
      });
      const result = await response.json();
      if (result.status === 'success') {
        setSaved(true);
        speak(`Workout saved! ${tracking.repCount} reps of ${finalExercise} recorded.`);
        onWorkoutSaved();
      }
    } catch (err) {
      console.error("Error saving workout session:", err);
      alert("Failed to save session to history database.");
    }
  };

  const formatTimer = (sec) => {
    const mins = Math.floor(sec / 60);
    const secs = sec % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  const { repCount, phase, feedback, exercise: currentExercise, confidencePct } = tracking;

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
                  {poseStatus === 'failed' ? (
                    <>
                      <AlertCircle size={48} style={{ opacity: 0.6, color: 'var(--danger)' }} />
                      <p style={{ color: 'var(--text-muted)', fontSize: '15px' }}>
                        Failed to load the pose detection model.
                      </p>
                      <button className="btn btn-secondary" onClick={retryLoad}>
                        <RefreshCw size={16} />
                        Retry Loading Model
                      </button>
                    </>
                  ) : (
                    <>
                      <Camera size={48} style={{ opacity: 0.5, color: 'var(--accent-primary)' }} />
                      <p style={{ color: 'var(--text-muted)', fontSize: '15px' }}>
                        {poseStatus === 'loading'
                          ? 'Loading pose detection model...'
                          : cameraMode === 'webcam'
                            ? 'Allow webcam access to count repetitions'
                            : 'Test system pipeline with demo squats video'}
                      </p>
                      <button className="btn btn-primary" onClick={startSession} disabled={poseStatus !== 'ready'}>
                        <Play size={16} fill="#000" />
                        {poseStatus === 'loading' ? 'Loading Model...' : 'Start Session'}
                      </button>
                    </>
                  )}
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

              {/* Reconnect banner: pose tracking keeps running locally */}
              {isActive && connState === 'reconnecting' && (
                <div className="reconnect-banner">
                  <RefreshCw size={16} className="animate-pulse-record" />
                  <span>Connection lost — reconnecting... (attempt {attempt})</span>
                </div>
              )}

              {isActive && connState === 'failed' && (
                <div className="reconnect-banner failed">
                  <WifiOff size={16} />
                  <span>Could not reconnect to the server.</span>
                  <button className="btn btn-secondary btn-inline" onClick={retry}>
                    Retry
                  </button>
                </div>
              )}
            </div>

            {/* Controls */}
            {(isActive || (repCount > 0 && !saved)) && (
              <div style={{ display: 'flex', gap: '16px', marginTop: '16px' }}>
                {isActive && (
                  <button className="btn btn-danger" style={{ flex: 1 }} onClick={stopSession}>
                    <Square size={16} fill="var(--danger)" />
                    Stop Session
                  </button>
                )}
                <button className="btn btn-primary" style={{ flex: 1 }} onClick={saveSession} disabled={repCount === 0}>
                  <CheckCircle2 size={16} />
                  Save Workout ({repCount} Reps)
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Tracking HUD */}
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
              <span style={{ color: 'var(--accent-primary)' }} ref={gaugePctRef}>0%</span>
            </div>
            <div className="gauge-container">
              <div className="gauge-bar" ref={gaugeBarRef} style={{ width: '0%' }} />
            </div>

            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: 'var(--text-muted)', marginTop: '8px' }}>
              <span ref={angleTextRef}>Joint Angle: 0°</span>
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
              <span style={{ fontWeight: '700' }}>{confidencePct}%</span>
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
    </div>
  );
}
