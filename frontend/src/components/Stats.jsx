import React from 'react';
import { TrendingUp, BarChart2, Calendar, Dumbbell, Award, Clock } from 'lucide-react';
import { SkeletonPanels, ErrorPanel } from './DataStatePanels';

export default function Stats({ stats, history, formatDuration, formatDate, dataStatus, onRetry }) {
  const breakdown = stats?.breakdown || [];
  const daily = stats?.daily || [];
  const overall = stats?.overall || { total_workouts: 0, total_reps: 0, total_duration: 0, unique_days: 0 };

  if (dataStatus !== 'ready') {
    return (
      <div>
        <div className="header-section">
          <div>
            <h1>Analytics & Stats</h1>
            <p className="subtitle">Track your long-term progression, repetition logs, and volume metrics.</p>
          </div>
        </div>
        {dataStatus === 'error' ? <ErrorPanel onRetry={onRetry} /> : <SkeletonPanels />}
      </div>
    );
  }

  // Generate SVG Line Chart for last 7 days reps
  const renderLineChart = () => {
    if (daily.length === 0) {
      return (
        <div style={{ textAlign: 'center', padding: '60px 0', color: 'var(--text-muted)' }}>
          <TrendingUp size={48} style={{ opacity: 0.3, marginBottom: '16px' }} />
          <p>No activity recorded yet for chart analysis.</p>
        </div>
      );
    }

    const width = 500;
    const height = 200;
    const padding = 35;

    // Get max reps to scale height
    const maxReps = Math.max(...daily.map(d => d.reps), 10);
    
    // Generate coordinate points
    const points = daily.map((d, index) => {
      const x = padding + (index / Math.max(daily.length - 1, 1)) * (width - padding * 2);
      const y = height - padding - (d.reps / maxReps) * (height - padding * 2);
      return { x, y, reps: d.reps, date: d.date };
    });

    // Generate SVG path string
    const linePath = points.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x} ${p.y}`).join(' ');
    
    // Generate filled gradient path
    const areaPath = points.length > 0 
      ? `${linePath} L ${points[points.length - 1].x} ${height - padding} L ${points[0].x} ${height - padding} Z` 
      : '';

    return (
      <div style={{ width: '100%', overflow: 'hidden' }}>
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height="100%" style={{ overflow: 'visible' }}>
          <defs>
            <linearGradient id="chartGradient" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="var(--accent-primary)" stopOpacity="0.4" />
              <stop offset="100%" stopColor="var(--accent-primary)" stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {/* Grid lines */}
          <line x1={padding} y1={padding} x2={width - padding} y2={padding} stroke="rgba(255,255,255,0.05)" strokeDasharray="3" />
          <line x1={padding} y1={(height) / 2} x2={width - padding} y2={(height) / 2} stroke="rgba(255,255,255,0.05)" strokeDasharray="3" />
          <line x1={padding} y1={height - padding} x2={width - padding} y2={height - padding} stroke="rgba(255,255,255,0.1)" />

          {/* Fill under line */}
          {areaPath && <path d={areaPath} fill="url(#chartGradient)" />}

          {/* Chart Path Line */}
          {linePath && (
            <path 
              d={linePath} 
              fill="none" 
              stroke="var(--accent-primary)" 
              strokeWidth="3" 
              strokeLinecap="round"
              filter="drop-shadow(0px 4px 10px rgba(195, 245, 60, 0.3))"
            />
          )}

          {/* Axis Labels */}
          {points.map((p, i) => (
            <g key={i}>
              {/* Dot marker */}
              <circle cx={p.x} cy={p.y} r="5" fill="#ffffff" stroke="var(--accent-primary)" strokeWidth="2.5" />
              
              {/* Rep value overlay */}
              <text x={p.x} y={p.y - 10} textAnchor="middle" fill="var(--text-main)" fontSize="10" fontWeight="700">
                {p.reps}
              </text>
              
              {/* Date label */}
              <text x={p.x} y={height - 15} textAnchor="middle" fill="var(--text-muted)" fontSize="9">
                {p.date.split('-').slice(1).join('/')}
              </text>
            </g>
          ))}
        </svg>
      </div>
    );
  };

  // Render Horizontal Bar Chart for Exercise Breakdown
  const renderBreakdownBars = () => {
    if (breakdown.length === 0) {
      return <p style={{ color: 'var(--text-muted)', textAlign: 'center', padding: '20px 0' }}>No exercise breakdown available yet.</p>;
    }

    const maxReps = Math.max(...breakdown.map(b => b.total_reps), 1);

    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
        {breakdown.map((item, index) => {
          const percentage = (item.total_reps / maxReps) * 100;
          return (
            <div key={index}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px', fontSize: '14px' }}>
                <span style={{ fontWeight: '700', textTransform: 'capitalize' }}>{item.exercise}</span>
                <span style={{ color: 'var(--text-muted)' }}>
                  <strong>{item.total_reps} reps</strong> ({item.sessions} workouts)
                </span>
              </div>
              <div 
                style={{ 
                  height: '10px', 
                  width: '100%', 
                  background: 'rgba(255, 255, 255, 0.05)', 
                  borderRadius: '5px', 
                  overflow: 'hidden'
                }}
              >
                <div 
                  style={{ 
                    height: '100%', 
                    width: `${percentage}%`, 
                    background: index % 2 === 0 ? 'var(--accent-primary)' : 'var(--accent-secondary)', 
                    borderRadius: '5px',
                    boxShadow: index % 2 === 0 
                      ? '0 0 10px rgba(195, 245, 60, 0.3)' 
                      : '0 0 10px rgba(0, 240, 255, 0.3)',
                    transition: 'width 0.5s ease-out'
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div>
      <div className="header-section">
        <div>
          <h1>Analytics & Stats</h1>
          <p className="subtitle">Track your long-term progression, repetition logs, and volume metrics.</p>
        </div>
      </div>

      <div className="metrics-grid">
        <div className="glass-panel metric-card">
          <div className="metric-header">
            <span>Workouts Done</span>
            <Dumbbell size={18} color="var(--accent-primary)" />
          </div>
          <div className="metric-val">{overall.total_workouts}</div>
          <div className="metric-trend">Total log frequency</div>
        </div>

        <div className="glass-panel metric-card accent-sec">
          <div className="metric-header">
            <span>Repetition Count</span>
            <Award size={18} color="var(--accent-secondary)" />
          </div>
          <div className="metric-val">{overall.total_reps}</div>
          <div className="metric-trend">Lifetime accumulated reps</div>
        </div>

        <div className="glass-panel metric-card">
          <div className="metric-header">
            <span>Active Minutes</span>
            <Clock size={18} color="var(--accent-primary)" />
          </div>
          <div className="metric-val">{Math.round(overall.total_duration / 60)}</div>
          <div className="metric-trend">Time under tension</div>
        </div>

        <div className="glass-panel metric-card accent-sec">
          <div className="metric-header">
            <span>Frequency</span>
            <Calendar size={18} color="var(--accent-secondary)" />
          </div>
          <div className="metric-val">{overall.unique_days} Days</div>
          <div className="metric-trend">Unique active days</div>
        </div>
      </div>

      <div className="dashboard-grid">
        {/* Weekly Progress Line Chart */}
        <div className="glass-panel">
          <h3 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '20px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <TrendingUp size={18} color="var(--accent-primary)" />
            Daily Repetition Progress
          </h3>
          {renderLineChart()}
        </div>

        {/* Volume Breakdown Bar Chart */}
        <div className="glass-panel">
          <h3 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '20px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <BarChart2 size={18} color="var(--accent-secondary)" />
            Volume Distribution
          </h3>
          {renderBreakdownBars()}
        </div>
      </div>

      {/* History table */}
      <div className="glass-panel" style={{ marginTop: '24px' }}>
        <h3 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '20px' }}>Full Workout History Log</h3>
        {history.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', textAlign: 'center', padding: '20px 0' }}>No history available yet.</p>
        ) : (
          <div className="table-container">
            <table className="custom-table">
              <thead>
                <tr>
                  <th>Exercise</th>
                  <th>Date & Time</th>
                  <th>Reps Completed</th>
                  <th>Duration</th>
                  <th>Avg. Confidence</th>
                </tr>
              </thead>
              <tbody>
                {history.map((session) => (
                  <tr key={session.id}>
                    <td>
                      <span className={`tag tag-${session.exercise.toLowerCase().replace(/[^a-z]/g, '')}`}>
                        {session.exercise}
                      </span>
                    </td>
                    <td>{formatDate(session.timestamp)}</td>
                    <td style={{ fontWeight: '700' }}>{session.reps}</td>
                    <td>{formatDuration(session.duration_seconds)}</td>
                    <td>{Math.round(session.avg_confidence * 100)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
