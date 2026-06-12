import { useEffect, useRef, useState } from 'react';

const MAX_ATTEMPTS = 8;
const BASE_DELAY_MS = 500;
const MAX_DELAY_MS = 8000;

function wsUrl() {
  const loc = window.location;
  const proto = loc.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${loc.host}/ws`;
}

// WebSocket connection with auto-reconnect (exponential backoff + jitter).
// connState: 'idle' | 'connecting' | 'connected' | 'reconnecting' | 'failed'
export default function useWorkoutSocket({ onMessage, onConnected, onConnectError }) {
  const [connState, setConnState] = useState('idle');
  const [attempt, setAttempt] = useState(0);

  const wsRef = useRef(null);
  const reconnectTimerRef = useRef(null);
  const attemptRef = useRef(0);
  const intentionalCloseRef = useRef(false);
  const everConnectedRef = useRef(false);

  // Keep latest callbacks without re-creating the socket handlers
  const callbacksRef = useRef({});
  useEffect(() => {
    callbacksRef.current = { onMessage, onConnected, onConnectError };
  });

  function scheduleReconnect() {
    if (attemptRef.current >= MAX_ATTEMPTS) {
      setConnState('failed');
      return;
    }
    attemptRef.current += 1;
    setAttempt(attemptRef.current);
    setConnState('reconnecting');
    const delay = Math.min(BASE_DELAY_MS * 2 ** (attemptRef.current - 1), MAX_DELAY_MS);
    const jitter = delay * 0.25 * Math.random();
    reconnectTimerRef.current = setTimeout(() => openSocket(true), delay + jitter);
  }

  function openSocket(isReconnect) {
    const ws = new WebSocket(wsUrl());
    wsRef.current = ws;

    ws.onopen = () => {
      attemptRef.current = 0;
      setAttempt(0);
      everConnectedRef.current = true;
      setConnState('connected');
      callbacksRef.current.onConnected?.(isReconnect);
    };

    ws.onmessage = (event) => callbacksRef.current.onMessage?.(event);

    ws.onclose = () => {
      if (wsRef.current === ws) wsRef.current = null;
      if (intentionalCloseRef.current) {
        setConnState('idle');
        return;
      }
      if (!everConnectedRef.current) {
        // Never connected at all (e.g. backend down on first start)
        setConnState('failed');
        callbacksRef.current.onConnectError?.();
        return;
      }
      scheduleReconnect();
    };

    ws.onerror = () => {
      // onclose always follows; reconnect is handled there
    };
  }

  function connect() {
    intentionalCloseRef.current = false;
    everConnectedRef.current = false;
    attemptRef.current = 0;
    setAttempt(0);
    setConnState('connecting');
    openSocket(false);
  }

  function disconnect() {
    intentionalCloseRef.current = true;
    clearTimeout(reconnectTimerRef.current);
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setConnState('idle');
  }

  // Manual retry after reaching the 'failed' state
  function retry() {
    intentionalCloseRef.current = false;
    attemptRef.current = 0;
    setAttempt(0);
    setConnState('reconnecting');
    openSocket(everConnectedRef.current);
  }

  function send(payload) {
    const ws = wsRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN) return false;
    try {
      ws.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }

  useEffect(() => {
    const refs = { intentionalCloseRef, reconnectTimerRef, wsRef };
    return () => {
      refs.intentionalCloseRef.current = true;
      clearTimeout(refs.reconnectTimerRef.current);
      refs.wsRef.current?.close();
    };
  }, []);

  return { connState, attempt, connect, disconnect, retry, send };
}
