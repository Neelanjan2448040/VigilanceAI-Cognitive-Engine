import sqlite3
import datetime
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sessions.db')

def init_db():
    """Initializes the SQLite database if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            focus_time REAL NOT NULL,
            total_alerts INTEGER NOT NULL,
            safety_grade TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def log_session(focus_time, total_alerts, safety_grade):
    """Saves a driving session to the database."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute('INSERT INTO sessions (timestamp, focus_time, total_alerts, safety_grade) VALUES (?, ?, ?, ?)',
              (timestamp, focus_time, total_alerts, safety_grade))
    conn.commit()
    conn.close()

def get_history():
    """Retrieves all past driving sessions."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT timestamp, focus_time, total_alerts, safety_grade FROM sessions ORDER BY id DESC LIMIT 10')
    rows = c.fetchall()
    conn.close()
    
    history = []
    for row in rows:
        history.append({
            "timestamp": row[0],
            "focus_time": row[1],
            "total_alerts": row[2],
            "safety_grade": row[3]
        })
    return history

# Initialize on import
init_db()
