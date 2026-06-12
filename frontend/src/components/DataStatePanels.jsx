import React from 'react';
import { AlertCircle, RefreshCw } from 'lucide-react';

export function SkeletonPanels() {
  return (
    <div>
      <div className="metrics-grid">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="glass-panel metric-card">
            <div className="skeleton skeleton-text" style={{ width: '40%' }} />
            <div className="skeleton skeleton-title" />
            <div className="skeleton skeleton-text" style={{ width: '70%' }} />
          </div>
        ))}
      </div>
      <div className="glass-panel">
        <div className="skeleton skeleton-title" style={{ width: '30%', marginBottom: '20px' }} />
        {[0, 1, 2].map((i) => (
          <div key={i} className="skeleton skeleton-row" />
        ))}
      </div>
    </div>
  );
}

export function ErrorPanel({ onRetry }) {
  return (
    <div className="glass-panel" style={{ textAlign: 'center', padding: '48px 24px' }}>
      <AlertCircle size={42} color="var(--danger)" style={{ opacity: 0.7, marginBottom: '16px' }} />
      <h2 style={{ fontSize: '18px', fontWeight: '700', marginBottom: '8px' }}>Couldn't load your data</h2>
      <p style={{ color: 'var(--text-muted)', fontSize: '14px', marginBottom: '20px' }}>
        The backend server didn't respond. Make sure it's running, then try again.
      </p>
      <button className="btn btn-secondary" onClick={onRetry} style={{ margin: '0 auto' }}>
        <RefreshCw size={16} />
        Retry
      </button>
    </div>
  );
}
