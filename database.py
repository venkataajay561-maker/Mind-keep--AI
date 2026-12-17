# Import sqlite3 (built into Python) to work with our SQLite database.
# Import os to safely build file and folder paths across Windows/Mac/Linux.
import os
import sqlite3

# Build the full path to our database file inside the "instance" folder:
# mindkeep-ai/instance/mindkeep.db
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
DATABASE_PATH = os.path.join(INSTANCE_DIR, "mindkeep.db")


def get_db_connection():
    """Open and return a connection to mindkeep.db."""
    # Make sure the "instance" folder exists before opening the database file.
    os.makedirs(INSTANCE_DIR, exist_ok=True)

    # Connect to mindkeep.db (SQLite creates the file automatically if missing).
    # timeout=15.0 waits briefly instead of failing immediately if another request writes.
    conn = sqlite3.connect(DATABASE_PATH, timeout=15.0)

    # Return rows like dictionaries so we can access columns by name (e.g. row["name"]).
    conn.row_factory = sqlite3.Row

    # Turn on foreign key checks and busy timeout for safer concurrent requests.
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def init_db():
    """Create the database file and required tables automatically if they do not exist."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # 1. Create the "students" table to store student account details.
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL
        )
        """
    )

    # 2. Create the "learning_records" table to store study and retention records.
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS learning_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            subject TEXT NOT NULL DEFAULT 'General',
            topic TEXT NOT NULL,
            study_time REAL NOT NULL DEFAULT 0,
            quiz_score REAL NOT NULL DEFAULT 0,
            revision_count INTEGER NOT NULL DEFAULT 0,
            retention_score REAL NOT NULL DEFAULT 0,
            date TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE
        )
        """
    )

    # If learning_records already existed from Step 3 (without the "subject" column),
    # add the "subject" column safely without deleting any existing records.
    existing_columns = [
        row["name"]
        for row in cursor.execute("PRAGMA table_info(learning_records)").fetchall()
    ]
    if "subject" not in existing_columns:
        cursor.execute(
            "ALTER TABLE learning_records ADD COLUMN subject TEXT NOT NULL DEFAULT 'General'"
        )

    # 3. Create the "password_resets" table for Forgot Password links.
    # Notice: we store token_hash (a one-way SHA-256 hash), NEVER the plain reset token.
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS password_resets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            token_hash TEXT NOT NULL UNIQUE,
            expires_at INTEGER NOT NULL,
            used INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE
        )
        """
    )

    # 4. Create the "revision_schedules" table for the Personalized Revision Planner.
    # The UNIQUE constraint helps prevent duplicate tasks for the same topic & date.
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS revision_schedules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            subject TEXT NOT NULL,
            topic TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            forgetting_risk INTEGER NOT NULL DEFAULT 0,
            retention_score INTEGER NOT NULL DEFAULT 0,
            priority TEXT NOT NULL,
            recommended_date TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Pending',
            completed_at TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (student_id) REFERENCES students (id) ON DELETE CASCADE,
            UNIQUE (student_id, subject, topic, recommended_date)
        )
        """
    )

    # Save the table changes and close the database connection cleanly.
    conn.commit()
    conn.close()
