import React, { useState, useEffect } from 'react';
import { LayoutDashboard, Dumbbell, BarChart3, Settings as SettingsIcon, Shield } from 'lucide-react';
import Dashboard from './components/Dashboard';
import Workout from './components/Workout';
import Stats from './components/Stats';
import Settings from './components/Settings';

export default function App() {
  const [activeTab, setActiveTab] = useState('dashboard');
  const [stats, setStats] = useState(null);
  const [history, setHistory] = useState([]);
  const [exercises, setExercises] = useState([]);
  const [voiceCoach, setVoiceCoach] = useState(true);
  const [dataStatus, setDataStatus] = useState('loading'); // 'loading' | 'ready' | 'error'
  const [workoutUnsaved, setWorkoutUnsaved] = useState(false);

  const fetchData = async () => {
    setDataStatus(prev => (prev === 'ready' ? prev : 'loading'));
    try {
      const [statsRes, historyRes, exercisesRes] = await Promise.all([
        fetch('/api/stats'),
        fetch('/api/history'),
        fetch('/api/exercises'),
      ]);
      if (!statsRes.ok || !historyRes.ok || !exercisesRes.ok) {
        throw new Error('One or more API requests failed');
      }
      setStats(await statsRes.json());
      setHistory(await historyRes.json());
      setExercises(await exercisesRes.json());
      setDataStatus('ready');
    } catch (err) {
      console.error("Error fetching dashboard data:", err);
      setDataStatus('error');
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

  // Confirm before navigating away from a workout with unsaved reps
  const navigateTo = (tab) => {
    if (tab !== activeTab && activeTab === 'workout' && workoutUnsaved) {
      if (!confirm('You have unsaved reps in this workout session. Leave without saving?')) return;
    }
    setActiveTab(tab);
  };

  const handleDeleteSession = async (id) => {
    try {
      const response = await fetch(`/api/history/${id}`, { method: 'DELETE' });
      const data = await response.json();
      if (data.status === 'success') {
        fetchData();
      }
    } catch (err) {
      console.error("Error deleting session:", err);
    }
  };

  const handleStartWorkout = (exerciseId) => {
    setActiveTab('workout');
    // Pre-select exercise inside Workout if needed
  };

  // Helper formatting functions
  const formatDuration = (sec) => {
    const mins = Math.floor(sec / 60);
    const secs = sec % 60;
    return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
  };

  const formatDate = (isoString) => {
    try {
      const date = new Date(isoString);
      return date.toLocaleDateString(undefined, { 
        month: 'short', 
        day: 'numeric', 
        hour: '2-digit', 
        minute: '2-digit' 
      });
    } catch (e) {
      return isoString;
    }
  };

  return (
    <div className="app-container">
      {/* Sidebar Navigation */}
      <aside className="sidebar">
        <div className="brand">
          <Shield size={26} color="var(--accent-primary)" fill="rgba(195, 245, 60, 0.2)" />
          <span>Gym<span className="brand-accent">Buddy</span></span>
        </div>

        <nav style={{ flex: 1 }}>
          <ul className="nav-menu">
            <li 
              className={`nav-item ${activeTab === 'dashboard' ? 'active' : ''}`}
              onClick={() => navigateTo('dashboard')}
            >
              <LayoutDashboard size={20} />
              <span>Dashboard</span>
            </li>
            
            <li 
              className={`nav-item ${activeTab === 'workout' ? 'active' : ''}`}
              onClick={() => navigateTo('workout')}
            >
              <Dumbbell size={20} />
              <span>Workout</span>
            </li>
            
            <li 
              className={`nav-item ${activeTab === 'stats' ? 'active' : ''}`}
              onClick={() => navigateTo('stats')}
            >
              <BarChart3 size={20} />
              <span>Analytics</span>
            </li>
            
            <li 
              className={`nav-item ${activeTab === 'settings' ? 'active' : ''}`}
              onClick={() => navigateTo('settings')}
            >
              <SettingsIcon size={20} />
              <span>Settings</span>
            </li>
          </ul>
        </nav>

        <div style={{ fontSize: '11px', color: 'var(--text-muted)', textAlign: 'center' }}>
          Gym Buddy v1.1 • Real-Time AI
        </div>
      </aside>

      {/* Main Panel Viewport */}
      <main className="main-content">
        {activeTab === 'dashboard' && (
          <Dashboard
            stats={stats}
            history={history}
            onStartWorkout={handleStartWorkout}
            onDeleteSession={handleDeleteSession}
            formatDuration={formatDuration}
            formatDate={formatDate}
            dataStatus={dataStatus}
            onRetry={fetchData}
          />
        )}

        {activeTab === 'workout' && (
          <Workout
            exercises={exercises}
            onWorkoutSaved={fetchData}
            voiceCoach={voiceCoach}
            setVoiceCoach={setVoiceCoach}
            onUnsavedChange={setWorkoutUnsaved}
          />
        )}

        {activeTab === 'stats' && (
          <Stats
            stats={stats}
            history={history}
            formatDuration={formatDuration}
            formatDate={formatDate}
            dataStatus={dataStatus}
            onRetry={fetchData}
          />
        )}
        
        {activeTab === 'settings' && (
          <Settings 
            voiceCoach={voiceCoach}
            setVoiceCoach={setVoiceCoach}
            onRefreshData={fetchData}
          />
        )}
      </main>
    </div>
  );
}
