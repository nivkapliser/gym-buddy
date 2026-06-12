import React, { useState } from 'react';
import { Volume2, VolumeX, Trash2, Database, ShieldAlert, Sliders, CheckCircle2 } from 'lucide-react';

const readStoredConfidence = () => {
  const stored = parseInt(localStorage.getItem('gb_min_confidence'), 10);
  return Number.isFinite(stored) ? Math.min(Math.max(stored, 70), 99) : 90;
};

export default function Settings({ voiceCoach, setVoiceCoach, onRefreshData }) {
  const [minConfidence, setMinConfidence] = useState(readStoredConfidence);

  const handleConfidenceChange = (value) => {
    setMinConfidence(value);
    localStorage.setItem('gb_min_confidence', String(value));
  };
  const [isClearing, setIsClearing] = useState(false);
  const [isSeeding, setIsSeeding] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');

  const getDaysAgoISO = (days) => {
    const d = new Date();
    d.setDate(d.getDate() - days);
    return d.toISOString();
  };

  const handleClearHistory = async () => {
    if (!confirm("Are you sure you want to permanently delete all workout history? This cannot be undone.")) return;
    
    setIsClearing(true);
    setStatusMsg('');
    
    try {
      const res = await fetch('/api/history-clear', { method: 'DELETE' });
      const data = await res.json();
      if (data.status === 'success') {
        setStatusMsg('Workout history cleared successfully!');
        onRefreshData();
      }
    } catch (err) {
      console.error(err);
      setStatusMsg('Error clearing database history.');
    } finally {
      setIsClearing(false);
    }
  };

  const handleSeedMockData = async () => {
    setIsSeeding(true);
    setStatusMsg('Generating workout records...');
    
    const mockWorkouts = [
      { exercise: 'Squats', reps: 12, duration: 40, confidence: 0.95, timestamp: getDaysAgoISO(6) },
      { exercise: 'Push-Ups', reps: 20, duration: 50, confidence: 0.97, timestamp: getDaysAgoISO(5) },
      { exercise: 'Triceps Dips', reps: 15, duration: 45, confidence: 0.92, timestamp: getDaysAgoISO(4) },
      { exercise: 'Pull-Ups', reps: 8, duration: 35, confidence: 0.94, timestamp: getDaysAgoISO(3) },
      { exercise: 'Squats', reps: 18, duration: 55, confidence: 0.98, timestamp: getDaysAgoISO(2) },
      { exercise: 'Push-Ups', reps: 25, duration: 60, confidence: 0.99, timestamp: getDaysAgoISO(1) },
      { exercise: 'Deadlift', reps: 10, duration: 30, confidence: 0.96, timestamp: getDaysAgoISO(0) }
    ];

    try {
      for (const workout of mockWorkouts) {
        await fetch('/api/history', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(workout)
        });
      }
      setStatusMsg('Mock workout database seeded successfully!');
      onRefreshData();
    } catch (err) {
      console.error(err);
      setStatusMsg('Error seeding mock data.');
    } finally {
      setIsSeeding(false);
    }
  };

  return (
    <div>
      <div className="header-section">
        <div>
          <h1>Settings</h1>
          <p className="subtitle">Configure training thresholds, database systems, and assistant preferences.</p>
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: '24px', maxWidth: '800px' }}>
        
        {/* System Status Banner */}
        {statusMsg && (
          <div 
            style={{ 
              background: 'rgba(16, 185, 129, 0.15)', 
              border: '1px solid rgba(16, 185, 129, 0.3)', 
              color: 'var(--success)', 
              padding: '16px', 
              borderRadius: '12px',
              display: 'flex',
              alignItems: 'center',
              gap: '12px',
              fontWeight: '600'
            }}
          >
            <CheckCircle2 size={20} />
            <span>{statusMsg}</span>
          </div>
        )}

        {/* Audio Coach Config */}
        <div className="glass-panel">
          <h2 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Volume2 size={20} color="var(--accent-primary)" />
            Voice Coach Preferences
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginBottom: '20px' }}>
            Enable verbal cues so you can focus entirely on form execution without looking at the screen.
          </p>
          
          <div className="toggle-container">
            <div>
              <div style={{ fontWeight: '600' }}>Vocal Repetition Counts</div>
              <div style={{ fontSize: '13px', color: 'var(--text-muted)' }}>Counts reps aloud in real-time.</div>
            </div>
            <label className="switch">
              <input 
                type="checkbox" 
                checked={voiceCoach} 
                onChange={(e) => setVoiceCoach(e.target.checked)} 
              />
              <span className="slider-toggle"></span>
            </label>
          </div>
        </div>

        {/* Classifier Threshold Config */}
        <div className="glass-panel">
          <h2 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Sliders size={20} color="var(--accent-secondary)" />
            Inference Calibration
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginBottom: '20px' }}>
            Tune model detection filters to optimize classification responsiveness.
          </p>
          
          <div className="form-group">
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px', fontSize: '14px', fontWeight: '600' }}>
              <span>Minimum Prediction Confidence</span>
              <span style={{ color: 'var(--accent-secondary)' }}>{minConfidence}%</span>
            </div>
            <div className="slider-container">
              <input 
                type="range" 
                min="70" 
                max="99" 
                value={minConfidence}
                onChange={(e) => handleConfidenceChange(parseInt(e.target.value))}
                className="slider-input"
              />
            </div>
            <div style={{ fontSize: '12px', color: 'var(--text-muted)', marginTop: '8px' }}>
              Higher values reduce false-positive detections, but require cleaner posture angles. Default is 90%.
              Applies to your next workout session.
            </div>
          </div>
        </div>

        {/* Database management */}
        <div className="glass-panel">
          <h2 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Database size={20} color="var(--accent-primary)" />
            Local Data & Logs
          </h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginBottom: '20px' }}>
            Reset history to start a clean slate, or pre-populate metrics with simulation data for analysis testing.
          </p>
          
          <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap' }}>
            <button 
              className="btn btn-secondary" 
              onClick={handleSeedMockData} 
              disabled={isSeeding}
              style={{ flex: 1, minWidth: '180px' }}
            >
              <Database size={16} />
              {isSeeding ? 'Seeding Data...' : 'Seed Mock Workouts'}
            </button>
            
            <button 
              className="btn btn-danger" 
              onClick={handleClearHistory} 
              disabled={isClearing}
              style={{ flex: 1, minWidth: '180px' }}
            >
              <Trash2 size={16} />
              {isClearing ? 'Clearing Data...' : 'Wipe Database History'}
            </button>
          </div>
        </div>

        {/* Health advisory */}
        <div 
          className="glass-panel" 
          style={{ 
            background: 'rgba(239, 68, 68, 0.03)', 
            borderColor: 'rgba(239, 68, 68, 0.15)',
            display: 'flex',
            gap: '16px',
            alignItems: 'flex-start'
          }}
        >
          <ShieldAlert size={24} color="var(--danger)" style={{ flexShrink: 0 }} />
          <div>
            <h3 style={{ fontSize: '15px', fontWeight: '700', color: 'var(--danger)', marginBottom: '4px' }}>Safety Advisory</h3>
            <p style={{ fontSize: '13px', color: 'var(--text-muted)', lineHeight: '1.4' }}>
              Gym Buddy uses pose tracking to assist in counting and general form monitoring. It is not a substitute for certified physical trainers. Stop immediately if you experience pain, dizziness, or chest tightness.
            </p>
          </div>
        </div>

      </div>
    </div>
  );
}
