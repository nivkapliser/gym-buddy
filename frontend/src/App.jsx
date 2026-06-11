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

  const fetchData = async () => {
    try {
      // Fetch stats
      const statsRes = await fetch('/api/stats');
      const statsData = await statsRes.json();
      setStats(statsData);

      // Fetch history
      const historyRes = await fetch('/api/history');
      const historyData = await historyRes.json();
      setHistory(historyData);

      // Fetch exercises list
      const exercisesRes = await fetch('/api/exercises');
      const exercisesData = await exercisesRes.json();
      setExercises(exercisesData);
    } catch (err) {
      console.error("Error fetching dashboard data:", err);
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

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
              onClick={() => setActiveTab('dashboard')}
            >
              <LayoutDashboard size={20} />
              <span>Dashboard</span>
            </li>
            
            <li 
              className={`nav-item ${activeTab === 'workout' ? 'active' : ''}`}
              onClick={() => setActiveTab('workout')}
            >
              <Dumbbell size={20} />
              <span>Workout</span>
            </li>
            
            <li 
              className={`nav-item ${activeTab === 'stats' ? 'active' : ''}`}
              onClick={() => setActiveTab('stats')}
            >
              <BarChart3 size={20} />
              <span>Analytics</span>
            </li>
            
            <li 
              className={`nav-item ${activeTab === 'settings' ? 'active' : ''}`}
              onClick={() => setActiveTab('settings')}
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
          />
        )}
        
        {activeTab === 'workout' && (
          <Workout 
            exercises={exercises}
            onWorkoutSaved={fetchData}
            voiceCoach={voiceCoach}
            setVoiceCoach={setVoiceCoach}
          />
        )}
        
        {activeTab === 'stats' && (
          <Stats 
            stats={stats} 
            history={history} 
            formatDuration={formatDuration}
            formatDate={formatDate}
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
