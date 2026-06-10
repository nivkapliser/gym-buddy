import sqlite3
from datetime import datetime
import os

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "gym_buddy.db")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize the database tables if they do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS workout_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            exercise TEXT NOT NULL,
            reps INTEGER NOT NULL,
            duration_seconds INTEGER NOT NULL,
            avg_confidence REAL NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def add_session(exercise: str, reps: int, duration_seconds: int, avg_confidence: float, timestamp: str = None):
    """Add a new workout session record."""
    conn = get_db_connection()
    cursor = conn.cursor()
    if not timestamp:
        timestamp = datetime.now().isoformat()
    cursor.execute("""
        INSERT INTO workout_sessions (timestamp, exercise, reps, duration_seconds, avg_confidence)
        VALUES (?, ?, ?, ?, ?)
    """, (timestamp, exercise, reps, duration_seconds, avg_confidence))
    conn.commit()
    session_id = cursor.lastrowid
    conn.close()
    return session_id

def get_sessions():
    """Retrieve all workout sessions sorted by timestamp descending."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM workout_sessions ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def delete_session(session_id: int):
    """Delete a session by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM workout_sessions WHERE id = ?", (session_id,))
    conn.commit()
    rows_deleted = cursor.rowcount
    conn.close()
    return rows_deleted > 0

def get_stats():
    """Fetch compiled statistics from history for dashboard visualizations."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. Overall stats
    cursor.execute("""
        SELECT 
            COUNT(*) as total_workouts,
            SUM(reps) as total_reps,
            SUM(duration_seconds) as total_duration,
            COUNT(DISTINCT DATE(timestamp)) as unique_days
        FROM workout_sessions
    """)
    overall = dict(cursor.fetchone())
    
    # Fill defaults
    overall["total_workouts"] = overall["total_workouts"] or 0
    overall["total_reps"] = overall["total_reps"] or 0
    overall["total_duration"] = overall["total_duration"] or 0
    overall["unique_days"] = overall["unique_days"] or 0

    # Calculate streak (consecutive days)
    cursor.execute("SELECT DISTINCT DATE(timestamp) as date FROM workout_sessions ORDER BY date DESC")
    dates = [row["date"] for row in cursor.fetchall()]
    streak = 0
    if dates:
        from datetime import date, timedelta
        today = date.today()
        yesterday = today - timedelta(days=1)
        
        # Format dates to compare
        date_strs = set(dates)
        check_date = today
        if today.isoformat() not in date_strs and yesterday.isoformat() not in date_strs:
            # Streak broken
            streak = 0
        else:
            if today.isoformat() not in date_strs:
                check_date = yesterday
            
            while check_date.isoformat() in date_strs:
                streak += 1
                check_date -= timedelta(days=1)
    
    overall["streak"] = streak

    # 2. Exercise breakdown
    cursor.execute("""
        SELECT 
            exercise,
            COUNT(*) as sessions,
            SUM(reps) as total_reps,
            SUM(duration_seconds) as total_duration,
            ROUND(AVG(avg_confidence), 3) as avg_confidence
        FROM workout_sessions
        GROUP BY exercise
    """)
    breakdown = [dict(row) for row in cursor.fetchall()]

    # 3. Daily history (for charts - last 7 days)
    cursor.execute("""
        SELECT 
            DATE(timestamp) as date,
            SUM(reps) as reps,
            SUM(duration_seconds) as duration
        FROM workout_sessions
        GROUP BY DATE(timestamp)
        ORDER BY date ASC
        LIMIT 7
    """)
    daily = [dict(row) for row in cursor.fetchall()]

    conn.close()
    return {
        "overall": overall,
        "breakdown": breakdown,
        "daily": daily
    }
