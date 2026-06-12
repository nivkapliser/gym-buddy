import React from 'react';
import { Play, Flame, Award, Clock, Dumbbell, Trash2, Calendar } from 'lucide-react';
import { SkeletonPanels, ErrorPanel } from './DataStatePanels';

export default function Dashboard({ stats, history, onStartWorkout, onDeleteSession, formatDuration, formatDate, dataStatus, onRetry }) {
  const overall = stats?.overall || { total_workouts: 0, total_reps: 0, total_duration: 0, streak: 0 };
  const recentSessions = history || [];

  if (dataStatus !== 'ready') {
    return (
      <div>
        <div className="header-section">
          <div>
            <h1>Dashboard</h1>
            <p className="subtitle">Welcome back! Ready for your workout today?</p>
          </div>
        </div>
        {dataStatus === 'error' ? <ErrorPanel onRetry={onRetry} /> : <SkeletonPanels />}
      </div>
    );
  }

  const quickStartExercises = [
    { id: 'squats', name: 'Squats', target: 'Legs & Glutes', color: 'tag-squats' },
    { id: 'push-ups', name: 'Push-Ups', target: 'Chest & Arms', color: 'tag-pushups' },
    { id: 'pull-ups', name: 'Pull-Ups', target: 'Back & Biceps', color: 'tag-pullups' },
    { id: 'triceps-dips', name: 'Triceps Dips', target: 'Triceps & Shoulders', color: 'tag-dips' }
  ];

  return (
    <div>
      <div className="header-section">
        <div>
          <h1>Dashboard</h1>
          <p className="subtitle">Welcome back! Ready for your workout today?</p>
        </div>
      </div>

      {/* Metrics Summary Grid */}
      <div className="metrics-grid">
        <div className="glass-panel metric-card">
          <div className="metric-header">
            <span>Workouts</span>
            <Dumbbell size={18} color="var(--accent-primary)" />
          </div>
          <div className="metric-val">{overall.total_workouts}</div>
          <div className="metric-trend">Total logged sessions</div>
        </div>

        <div className="glass-panel metric-card accent-sec">
          <div className="metric-header">
            <span>Total Reps</span>
            <Award size={18} color="var(--accent-secondary)" />
          </div>
          <div className="metric-val">{overall.total_reps}</div>
          <div className="metric-trend">Repetitions completed</div>
        </div>

        <div className="glass-panel metric-card">
          <div className="metric-header">
            <span>Active Time</span>
            <Clock size={18} color="var(--accent-primary)" />
          </div>
          <div className="metric-val">{Math.round(overall.total_duration / 60)}m</div>
          <div className="metric-trend">{overall.total_duration} total seconds</div>
        </div>

        <div className="glass-panel metric-card accent-sec">
          <div className="metric-header">
            <span>Streak</span>
            <Flame size={18} color="var(--accent-secondary)" />
          </div>
          <div className="metric-val">{overall.streak} Days</div>
          <div className="metric-trend">Consecutive active days</div>
        </div>
      </div>

      <div className="dashboard-grid">
        {/* Recent Workouts Log */}
        <div className="glass-panel">
          <h2 style={{ marginBottom: '20px', fontSize: '20px', fontWeight: '700' }}>Recent Workouts</h2>
          {recentSessions.length === 0 ? (
            <div style={{ textAlign: 'center', padding: '40px 0', color: 'var(--text-muted)' }}>
              <Dumbbell size={48} style={{ opacity: 0.3, marginBottom: '16px' }} />
              <p>No workouts recorded yet. Start training to log stats!</p>
            </div>
          ) : (
            <div className="table-container">
              <table className="custom-table">
                <thead>
                  <tr>
                    <th>Exercise</th>
                    <th>Date & Time</th>
                    <th>Reps</th>
                    <th>Duration</th>
                    <th>Confidence</th>
                    <th style={{ textAlign: 'right' }}>Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {recentSessions.slice(0, 5).map((session) => (
                    <tr key={session.id}>
                      <td>
                        <span className={`tag tag-${session.exercise.toLowerCase().replace(/[^a-z]/g, '')}`}>
                          {session.exercise}
                        </span>
                      </td>
                      <td style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                        <Calendar size={14} className="text-muted" />
                        {formatDate(session.timestamp)}
                      </td>
                      <td style={{ fontWeight: '700' }}>{session.reps}</td>
                      <td>{formatDuration(session.duration_seconds)}</td>
                      <td>{Math.round(session.avg_confidence * 100)}%</td>
                      <td style={{ textAlign: 'right' }}>
                        <button 
                          className="btn btn-danger" 
                          style={{ padding: '6px 10px', borderRadius: '8px' }}
                          onClick={() => onDeleteSession(session.id)}
                        >
                          <Trash2 size={14} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        {/* Quick Start Panel */}
        <div className="glass-panel" style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          <h2 style={{ fontSize: '20px', fontWeight: '700' }}>Quick Start</h2>
          <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginTop: '-10px' }}>
            Jump straight into an exercise session with real-time pose tracking.
          </p>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
            {quickStartExercises.map((ex) => (
              <div 
                key={ex.id}
                className="glass-panel glass-panel-interactive" 
                style={{ padding: '16px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
                onClick={() => onStartWorkout(ex.id)}
              >
                <div>
                  <h3 style={{ fontSize: '16px', fontWeight: '700' }}>{ex.name}</h3>
                  <span style={{ fontSize: '12px', color: 'var(--text-muted)' }}>{ex.target}</span>
                </div>
                <div 
                  style={{ 
                    background: 'rgba(255, 255, 255, 0.05)', 
                    borderRadius: '50%', 
                    width: '36px', 
                    height: '36px', 
                    display: 'flex', 
                    alignItems: 'center', 
                    justifyContent: 'center',
                    border: '1px solid var(--panel-border)'
                  }}
                >
                  <Play size={16} fill="var(--accent-primary)" color="var(--accent-primary)" />
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
