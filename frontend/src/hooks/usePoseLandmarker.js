import { useCallback, useEffect, useRef, useState } from 'react';
import { FilesetResolver, PoseLandmarker } from '@mediapipe/tasks-vision';

const WASM_PATH = '/mediapipe/wasm';
const MODEL_PATH = '/models/pose_landmarker_full.task';

// Module-level singleton: the landmarker survives tab switches so the
// (~9 MB) model loads once per page, not once per Workout mount.
let landmarkerPromise = null;

async function createLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(WASM_PATH);
  const optionsFor = (delegate) => ({
    baseOptions: { modelAssetPath: MODEL_PATH, delegate },
    runningMode: 'VIDEO',
    numPoses: 1,
    // Matches the confidences the backend's Python pipeline used
    minPoseDetectionConfidence: 0.7,
    minPosePresenceConfidence: 0.7,
    minTrackingConfidence: 0.7,
  });
  try {
    return await PoseLandmarker.createFromOptions(fileset, optionsFor('GPU'));
  } catch (err) {
    console.warn('Pose landmarker GPU delegate failed, falling back to CPU:', err);
    return await PoseLandmarker.createFromOptions(fileset, optionsFor('CPU'));
  }
}

export default function usePoseLandmarker() {
  const [status, setStatus] = useState('loading'); // 'loading' | 'ready' | 'failed'
  const landmarkerRef = useRef(null);

  const startLoading = useCallback(() => {
    if (!landmarkerPromise) landmarkerPromise = createLandmarker();
    landmarkerPromise
      .then((landmarker) => {
        landmarkerRef.current = landmarker;
        setStatus('ready');
      })
      .catch((err) => {
        console.error('Failed to load pose landmarker:', err);
        landmarkerPromise = null; // allow retry
        setStatus('failed');
      });
  }, []);

  useEffect(() => {
    startLoading();
  }, [startLoading]);

  const retryLoad = useCallback(() => {
    setStatus('loading');
    startLoading();
  }, [startLoading]);

  // Returns the PoseLandmarkerResult, or null while loading.
  // timestampMs must be strictly increasing across calls.
  const detectForVideo = useCallback((video, timestampMs) => {
    if (!landmarkerRef.current) return null;
    return landmarkerRef.current.detectForVideo(video, timestampMs);
  }, []);

  return { status, detectForVideo, retryLoad };
}
