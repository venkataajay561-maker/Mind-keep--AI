# Standard library imports
from datetime import datetime
from email.message import EmailMessage
from functools import wraps
import hashlib
import math
import os
import secrets
import smtplib
import time

# Flask imports:
# - Flask: creates the web application
# - render_template: shows HTML files from the templates/ folder
# - request: reads form data submitted by the user
# - redirect & url_for: sends the user to another page
# - session: remembers which student is currently logged in
# - flash: shows one-time success or error messages on the next page
from flask import Flask, flash, redirect, render_template, request, session, url_for

# Werkzeug security helpers hash passwords safely so plain-text passwords are never saved.
from werkzeug.security import check_password_hash, generate_password_hash

# Import our database helper functions from database.py.
from database import get_db_connection, init_db

# Import our Scikit-learn retention prediction, planner, and analytics helpers.
from ml_model import (
    analyze_student_retention,
    build_learning_analytics,
    build_revision_plan,
)

# Create our Flask web application.
app = Flask(__name__)

# Secret key is required by Flask to sign session cookies and flash messages securely.
# Reads MINDKEEP_SECRET_KEY from environment variables, or generates a random runtime key.
app.secret_key = os.environ.get("MINDKEEP_SECRET_KEY") or secrets.token_hex(32)

# Password reset links expire after 15 minutes (15 * 60 = 900 seconds).
RESET_TOKEN_EXPIRY_MINUTES = 15

# Automatically create mindkeep.db and its tables when the application starts.
init_db()


def login_required(view_function):
    """Protect pages so only logged-in students can open them."""

    @wraps(view_function)
    def wrapped_view(*args, **kwargs):
        # If no student_id is saved in the session, send the user to the login page.
        if "student_id" not in session:
            flash("Please log in to access your dashboard.", "error")
            return redirect(url_for("login"))
        return view_function(*args, **kwargs)

    return wrapped_view


def hash_reset_token(raw_token):
    """Convert a raw reset token into a one-way SHA-256 hash for safe database storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_reset_token(student_id, expiry_minutes=RESET_TOKEN_EXPIRY_MINUTES):
    """Generate a unique reset token, store its hash in SQLite, and return the raw token."""
    # secrets.token_urlsafe creates a cryptographically secure random string.
    raw_token = secrets.token_urlsafe(32)
    token_hash = hash_reset_token(raw_token)
    expires_at = int(time.time()) + (expiry_minutes * 60)
    created_at = datetime.utcnow().isoformat()

    conn = get_db_connection()
    try:
        # Mark any older unused reset tokens for this student as used so only the newest link works.
        conn.execute(
            "UPDATE password_resets SET used = 1 WHERE student_id = ? AND used = 0",
            (student_id,),
        )
        # Store ONLY the hashed token in mindkeep.db (never plain text).
        conn.execute(
            """
            INSERT INTO password_resets (student_id, token_hash, expires_at, used, created_at)
            VALUES (?, ?, ?, 0, ?)
            """,
            (student_id, token_hash, expires_at, created_at),
        )
        conn.commit()
    finally:
        conn.close()
    return raw_token


def get_valid_reset_record(raw_token):
    """Look up a reset token by its hash and verify it is unused and not expired."""
    if not raw_token:
        return None

    token_hash = hash_reset_token(raw_token)
    now_timestamp = int(time.time())

    conn = get_db_connection()
    try:
        record = conn.execute(
            """
            SELECT * FROM password_resets
            WHERE token_hash = ? AND used = 0 AND expires_at >= ?
            """,
            (token_hash, now_timestamp),
        ).fetchone()
    finally:
        conn.close()
    return record


def send_password_reset_email(recipient_email, student_name, reset_url):
    """
    Send the password reset link via SMTP using environment variables.
    If email credentials are not set (development mode), print the link in the server console.
    """
    mail_server = os.environ.get("MAIL_SERVER", "").strip()
    mail_port = int(os.environ.get("MAIL_PORT", "587"))
    mail_username = os.environ.get("MAIL_USERNAME", "").strip()
    mail_password = os.environ.get("MAIL_PASSWORD", "").strip()
    mail_sender = os.environ.get("MAIL_SENDER", mail_username).strip()

    # Development fallback when SMTP environment variables are not configured.
    if not mail_server or not mail_username or not mail_password:
        print("\n" + "=" * 65, flush=True)
        print("MINDKEEP AI - DEVELOPMENT EMAIL PREVIEW (SMTP NOT CONFIGURED)", flush=True)
        print(f"To: {recipient_email}", flush=True)
        print(f"Subject: MindKeep AI - Reset Your Password", flush=True)
        print(
            f"Hi {student_name}, click this link within {RESET_TOKEN_EXPIRY_MINUTES} minutes to reset your password:",
            flush=True,
        )
        print(reset_url, flush=True)
        print("=" * 65 + "\n", flush=True)
        return False

    # Build the email message.
    msg = EmailMessage()
    msg["Subject"] = "MindKeep AI - Password Reset Link"
    msg["From"] = mail_sender
    msg["To"] = recipient_email
    msg.set_content(
        f"Hi {student_name},\n\n"
        f"We received a request to reset your MindKeep AI password.\n"
        f"Open the link below within {RESET_TOKEN_EXPIRY_MINUTES} minutes to set a new password:\n\n"
        f"{reset_url}\n\n"
        f"If you did not request this, you can safely ignore this email.\n"
    )

    # Connect securely using TLS and send the email.
    with smtplib.SMTP(mail_server, mail_port, timeout=15) as smtp:
        smtp.starttls()
        smtp.login(mail_username, mail_password)
        smtp.send_message(msg)
    return True


# Homepage route ("/")
@app.route("/")
def home():
    # Open a connection to mindkeep.db and check which tables exist.
    conn = get_db_connection()
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    conn.close()

    # Turn the table names into a readable comma-separated string.
    table_names = ", ".join(row["name"] for row in rows)
    return render_template("home.html", table_names=table_names)


# Registration route ("/register")
@app.route("/register", methods=["GET", "POST"])
def register():
    # If the student is already logged in, take them straight to the dashboard.
    if "student_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        # Read the values typed into the registration form.
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        # 1. Check that all fields are filled out.
        if not name or not email or not password or not confirm_password:
            flash("Please fill in all registration fields.", "error")
            return render_template(
                "register.html", form_name=name, form_email=email
            )

        # 2. Check minimum password length.
        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
            return render_template(
                "register.html", form_name=name, form_email=email
            )

        # 3. Check that password and confirm password match.
        if password != confirm_password:
            flash("Passwords do not match. Please try again.", "error")
            return render_template(
                "register.html", form_name=name, form_email=email
            )

        conn = get_db_connection()

        # 4. Check whether this email is already registered in the students table.
        existing_student = conn.execute(
            "SELECT id FROM students WHERE email = ?", (email,)
        ).fetchone()

        if existing_student is not None:
            conn.close()
            flash(
                "An account with this email is already registered. Please log in.",
                "error",
            )
            return render_template(
                "register.html", form_name=name, form_email=email
            )

        # 5. Hash the password securely before saving to SQLite (never save plain text!).
        hashed_password = generate_password_hash(password)

        # 6. Insert the new student into the students table.
        conn.execute(
            "INSERT INTO students (name, email, password) VALUES (?, ?, ?)",
            (name, email, hashed_password),
        )
        conn.commit()
        conn.close()

        flash("Registration successful! Please log in with your email and password.", "success")
        return redirect(url_for("login"))

    # Show the empty registration page when visited with GET.
    return render_template("register.html")


# Login route ("/login")
@app.route("/login", methods=["GET", "POST"])
def login():
    # If the student is already logged in, redirect to the dashboard.
    if "student_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Please enter both your email and password.", "error")
            return render_template("login.html", form_email=email)

        # Look up the student by email in mindkeep.db.
        conn = get_db_connection()
        student = conn.execute(
            "SELECT * FROM students WHERE email = ?", (email,)
        ).fetchone()
        conn.close()

        # Verify the student exists AND the typed password matches the saved hash.
        if student is None or not check_password_hash(student["password"], password):
            flash("Invalid email or password. Please try again.", "error")
            return render_template("login.html", form_email=email)

        # Save the logged-in student's information in the Flask session.
        session.clear()
        session["student_id"] = student["id"]
        session["student_name"] = student["name"]
        session["student_email"] = student["email"]

        flash(f"Welcome back, {student['name']}!", "success")
        return redirect(url_for("dashboard"))

    return render_template("login.html")


# Forgot Password route ("/forgot-password")
@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if "student_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()

        if not email:
            flash("Please enter your email address.", "error")
            return render_template("forgot_password.html", form_email=email)

        # Look up the student by email.
        conn = get_db_connection()
        student = conn.execute(
            "SELECT id, name, email FROM students WHERE email = ?", (email,)
        ).fetchone()
        conn.close()

        # Only generate and send a link if the student exists,
        # BUT always show the same message on the page so emails are never leaked.
        if student is not None:
            raw_token = create_reset_token(student["id"])
            reset_url = url_for("reset_password", token=raw_token, _external=True)
            try:
                send_password_reset_email(student["email"], student["name"], reset_url)
            except Exception as exc:
                print(f"[MindKeep AI] Could not send reset email: {exc}", flush=True)

        flash(
            "If an account with that email exists, a password reset link has been sent (valid for 15 minutes).",
            "info",
        )
        return redirect(url_for("login"))

    return render_template("forgot_password.html")


# Reset Password route ("/reset-password/<token>")
@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    # Verify the token exists, is unused, and has not expired after 15 minutes.
    reset_record = get_valid_reset_record(token)
    if reset_record is None:
        flash(
            "This password reset link is invalid or has expired. Please request a new one.",
            "error",
        )
        return redirect(url_for("forgot_password"))

    if request.method == "POST":
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not new_password or not confirm_password:
            flash("Please fill in both password fields.", "error")
            return render_template("reset_password.html", token=token)

        if len(new_password) < 6:
            flash("New password must be at least 6 characters long.", "error")
            return render_template("reset_password.html", token=token)

        if new_password != confirm_password:
            flash("Passwords do not match. Please try again.", "error")
            return render_template("reset_password.html", token=token)

        # Hash the new password before saving it in the students table.
        hashed_password = generate_password_hash(new_password)

        conn = get_db_connection()
        conn.execute(
            "UPDATE students SET password = ? WHERE id = ?",
            (hashed_password, reset_record["student_id"]),
        )
        # Mark the reset token as used so the link cannot be reused.
        conn.execute(
            "UPDATE password_resets SET used = 1 WHERE student_id = ?",
            (reset_record["student_id"],),
        )
        conn.commit()
        conn.close()

        flash(
            "Your password has been reset successfully! Please log in with your new password.",
            "success",
        )
        return redirect(url_for("login"))

    return render_template("reset_password.html", token=token)


def parse_learning_record_form(form):
    """Validate and convert learning record form inputs into clean numbers and text."""
    subject = form.get("subject", "").strip()
    topic = form.get("topic", "").strip()
    study_time_raw = form.get("study_time", "").strip()
    quiz_score_raw = form.get("quiz_score", "").strip()
    revision_count_raw = form.get("revision_count", "").strip()

    if not subject or not topic:
        return None, "Please enter both a subject and a topic."

    try:
        study_time = float(study_time_raw)
    except ValueError:
        return None, "Study time must be a valid number of minutes."

    if not math.isfinite(study_time) or study_time <= 0 or study_time > 1440:
        return None, "Study time must be a valid number between 1 and 1440 minutes."

    try:
        quiz_score = float(quiz_score_raw)
    except ValueError:
        return None, "Quiz score must be a valid number between 0 and 100."

    if not math.isfinite(quiz_score) or quiz_score < 0 or quiz_score > 100:
        return None, "Quiz score must be a valid number between 0 and 100."

    try:
        revision_count = int(revision_count_raw)
    except ValueError:
        return None, "Revision count must be a whole number (0 or higher)."

    if revision_count < 0 or revision_count > 1000:
        return None, "Revision count must be between 0 and 1000."

    return {
        "subject": subject,
        "topic": topic,
        "study_time": round(study_time, 1),
        "quiz_score": round(quiz_score, 1),
        "revision_count": revision_count,
    }, None


def sync_and_load_revision_planner(conn, student_id, forgetting_risks):
    """
    Generate personalized revision tasks without duplicates, save them in SQLite,
    and organize them into Today's, Upcoming, High-Priority, and Completed lists.
    """
    today_date = datetime.now().date()
    today_str = today_date.strftime("%Y-%m-%d")
    now_iso = datetime.utcnow().isoformat()

    recommended_plan = build_revision_plan(forgetting_risks, reference_date=today_date)

    existing_rows = conn.execute(
        """
        SELECT * FROM revision_schedules
        WHERE student_id = ?
        ORDER BY recommended_date ASC, id DESC
        """,
        (student_id,),
    ).fetchall()

    pending_by_topic = {}
    completed_today_topics = set()
    existing_schedule_keys = set()

    for row in existing_rows:
        topic_key = (row["subject"].strip().lower(), row["topic"].strip().lower())
        schedule_key = (topic_key[0], topic_key[1], row["recommended_date"])
        existing_schedule_keys.add(schedule_key)

        if row["status"] == "Pending" and topic_key not in pending_by_topic:
            pending_by_topic[topic_key] = row
        elif row["status"] == "Completed" and row["completed_at"] == today_str:
            completed_today_topics.add(topic_key)

    changed = False
    for plan in recommended_plan:
        topic_key = (plan["subject"].strip().lower(), plan["topic"].strip().lower())
        schedule_key = (topic_key[0], topic_key[1], plan["recommended_date"])

        if topic_key in pending_by_topic:
            existing = pending_by_topic[topic_key]
            # Keep the existing pending row updated without creating duplicates.
            new_date = existing["recommended_date"]
            if (
                plan["recommended_date"] < existing["recommended_date"]
                and schedule_key not in existing_schedule_keys
            ):
                existing_schedule_keys.discard(
                    (topic_key[0], topic_key[1], existing["recommended_date"])
                )
                existing_schedule_keys.add(schedule_key)
                new_date = plan["recommended_date"]

            conn.execute(
                """
                UPDATE revision_schedules
                SET risk_level = ?, forgetting_risk = ?, retention_score = ?,
                    priority = ?, recommended_date = ?
                WHERE id = ? AND student_id = ?
                """,
                (
                    plan["risk_level"],
                    plan["forgetting_risk"],
                    plan["retention_score"],
                    plan["priority"],
                    new_date,
                    existing["id"],
                    student_id,
                ),
            )
            changed = True
        elif topic_key in completed_today_topics or schedule_key in existing_schedule_keys:
            # Never create duplicate tasks for the same topic/schedule or repeat same-day completions.
            continue
        else:
            conn.execute(
                """
                INSERT OR IGNORE INTO revision_schedules
                    (student_id, subject, topic, risk_level, forgetting_risk,
                     retention_score, priority, recommended_date, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Pending', ?)
                """,
                (
                    student_id,
                    plan["subject"],
                    plan["topic"],
                    plan["risk_level"],
                    plan["forgetting_risk"],
                    plan["retention_score"],
                    plan["priority"],
                    plan["recommended_date"],
                    now_iso,
                ),
            )
            existing_schedule_keys.add(schedule_key)
            changed = True

    if changed:
        conn.commit()

    all_rows = conn.execute(
        """
        SELECT * FROM revision_schedules
        WHERE student_id = ?
        ORDER BY recommended_date ASC, id DESC
        """,
        (student_id,),
    ).fetchall()

    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    today_tasks = []
    upcoming_tasks = []
    completed_tasks = []
    high_priority_tasks = []

    for row in all_rows:
        item = dict(row)
        try:
            sched_date = datetime.strptime(item["recommended_date"], "%Y-%m-%d").date()
            delta = (sched_date - today_date).days
        except (TypeError, ValueError):
            delta = 0

        if delta == 0:
            item["date_label"] = "Today"
        elif delta < 0:
            days_late = abs(delta)
            item["date_label"] = f"Overdue ({days_late} day{'s' if days_late != 1 else ''})"
        else:
            item["date_label"] = f"In {delta} day{'s' if delta != 1 else ''}"

        if item["risk_level"] == "High Risk":
            item["risk_css"] = "high"
        elif item["risk_level"] == "Medium Risk":
            item["risk_css"] = "medium"
        else:
            item["risk_css"] = "low"

        item["priority_css"] = item["priority"].lower()

        if item["status"] == "Completed":
            completed_tasks.append(item)
        else:
            if item["priority"] == "High":
                high_priority_tasks.append(item)
            if item["recommended_date"] <= today_str:
                today_tasks.append(item)
            else:
                upcoming_tasks.append(item)

    today_tasks.sort(
        key=lambda t: (priority_rank.get(t["priority"], 3), t["recommended_date"], -t["forgetting_risk"])
    )
    upcoming_tasks.sort(
        key=lambda t: (t["recommended_date"], priority_rank.get(t["priority"], 3), -t["forgetting_risk"])
    )
    completed_tasks.sort(
        key=lambda t: (t["completed_at"] or "", t["id"]), reverse=True
    )
    high_priority_tasks.sort(key=lambda t: (t["recommended_date"], -t["forgetting_risk"]))

    return {
        "today_tasks": today_tasks,
        "upcoming_tasks": upcoming_tasks,
        "completed_tasks": completed_tasks,
        "high_priority_tasks": high_priority_tasks,
    }


def get_student_learning_summary(student_id):
    """
    Load only the logged-in student's learning records, run the Scikit-learn
    knowledge retention model, save updated retention scores, sync the revision
    planner, and compute summary totals.
    """
    conn = get_db_connection()
    try:
        records = conn.execute(
            """
            SELECT id, subject, topic, study_time, quiz_score, revision_count, retention_score, date
            FROM learning_records
            WHERE student_id = ?
            ORDER BY id DESC
            """,
            (student_id,),
        ).fetchall()

        # Run the Scikit-learn prediction model specifically for this student's records.
        ml_analysis = analyze_student_retention(records)

        # Save the predicted retention scores back into learning_records in SQLite.
        if ml_analysis["updates"]:
            conn.executemany(
                """
                UPDATE learning_records
                SET retention_score = ?
                WHERE id = ? AND student_id = ?
                """,
                [(score, rec_id, student_id) for score, rec_id in ml_analysis["updates"]],
            )
            conn.commit()

        # Sync and load the personalized revision schedule for this student only.
        planner = sync_and_load_revision_planner(
            conn, student_id, ml_analysis["forgetting_risks"]
        )
    finally:
        conn.close()

    predicted_records = ml_analysis["predicted_records"]
    total_records = len(predicted_records)
    # Count unique (subject, topic) combinations studied by this student.
    unique_topics = {
        (row["subject"].strip().lower(), row["topic"].strip().lower())
        for row in predicted_records
    }
    total_topics = len(unique_topics)

    if total_records > 0:
        avg_quiz_score = round(
            sum(row["quiz_score"] for row in predicted_records) / total_records, 1
        )
        total_study = sum(row["study_time"] for row in predicted_records)
        total_study_minutes = (
            int(total_study) if total_study == int(total_study) else round(total_study, 1)
        )
        total_revisions = sum(int(row["revision_count"]) for row in predicted_records)
    else:
        avg_quiz_score = 0.0
        total_study_minutes = 0
        total_revisions = 0

    total_study_hours = round(total_study_minutes / 60.0, 1) if total_study_minutes > 0 else 0.0
    completed_revisions_count = len(planner["completed_tasks"])
    pending_revisions_count = len(planner["today_tasks"]) + len(planner["upcoming_tasks"])

    analytics = build_learning_analytics(
        predicted_records,
        ml_analysis["forgetting_risks"],
        ml_analysis["risk_counts"],
        planner,
    )

    return {
        "records": predicted_records,
        "total_records": total_records,
        "total_topics": total_topics,
        "avg_quiz_score": avg_quiz_score,
        "total_study_minutes": total_study_minutes,
        "total_study_hours": total_study_hours,
        "total_revisions": total_revisions,
        "completed_revisions_count": completed_revisions_count,
        "pending_revisions_count": pending_revisions_count,
        "overall_retention": ml_analysis["overall_retention"],
        "overall_category": ml_analysis["overall_category"],
        "model_info": ml_analysis["model_info"],
        "recommendations": ml_analysis["recommendations"],
        "forgetting_risks": ml_analysis["forgetting_risks"],
        "risk_counts": ml_analysis["risk_counts"],
        "stale_topics_count": ml_analysis["stale_topics_count"],
        "has_sufficient_data": ml_analysis["has_sufficient_data"],
        "planner": planner,
        "analytics": analytics,
    }


# Protected student dashboard route ("/dashboard")
@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    # Fetch the logged-in student's current details from the database.
    conn = get_db_connection()
    student = conn.execute(
        "SELECT id, name, email FROM students WHERE id = ?",
        (session["student_id"],),
    ).fetchone()

    if student is None:
        conn.close()
        session.clear()
        flash("Your session expired. Please log in again.", "error")
        return redirect(url_for("login"))

    # If the student clicked "Save Learning Record", validate and store the new record.
    if request.method == "POST":
        cleaned, error_message = parse_learning_record_form(request.form)
        if error_message:
            conn.close()
            flash(error_message, "error")
            summary = get_student_learning_summary(student["id"])
            return render_template(
                "dashboard.html",
                student_name=student["name"],
                student_email=student["email"],
                form_data=request.form,
                **summary,
            )

        today_date = datetime.now().strftime("%Y-%m-%d")
        # Save the record linked specifically to this student's id.
        # retention_score stays 0 for now until we build the AI model in the next step.
        conn.execute(
            """
            INSERT INTO learning_records
                (student_id, subject, topic, study_time, quiz_score, revision_count, retention_score, date)
            VALUES (?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                student["id"],
                cleaned["subject"],
                cleaned["topic"],
                cleaned["study_time"],
                cleaned["quiz_score"],
                cleaned["revision_count"],
                today_date,
            ),
        )
        conn.commit()
        conn.close()

        flash("Learning record saved successfully!", "success")
        return redirect(url_for("dashboard"))

    conn.close()
    summary = get_student_learning_summary(student["id"])
    return render_template(
        "dashboard.html",
        student_name=student["name"],
        student_email=student["email"],
        form_data=None,
        **summary,
    )


# Mark a revision task as completed ("/complete-revision/<task_id>")
@app.route("/complete-revision/<int:task_id>", methods=["POST"])
@login_required
def complete_revision(task_id):
    student_id = session["student_id"]
    today_str = datetime.now().strftime("%Y-%m-%d")

    conn = get_db_connection()
    # Ensure the logged-in student owns this revision task.
    task = conn.execute(
        "SELECT * FROM revision_schedules WHERE id = ? AND student_id = ?",
        (task_id, student_id),
    ).fetchone()

    if task is None:
        conn.close()
        flash("Revision task not found or access denied.", "error")
        return redirect(url_for("dashboard"))

    if task["status"] == "Completed":
        conn.close()
        flash("This revision task is already marked as completed.", "info")
        return redirect(url_for("dashboard"))

    # 1. Mark the revision task as Completed in revision_schedules.
    conn.execute(
        """
        UPDATE revision_schedules
        SET status = 'Completed', completed_at = ?
        WHERE id = ? AND student_id = ?
        """,
        (today_str, task_id, student_id),
    )

    # 2. Update the student's latest matching learning record revision count and date
    # so AI retention and forgetting risk reflect this completed revision right away.
    latest_record = conn.execute(
        """
        SELECT id FROM learning_records
        WHERE student_id = ? AND LOWER(TRIM(subject)) = LOWER(TRIM(?))
          AND LOWER(TRIM(topic)) = LOWER(TRIM(?))
        ORDER BY date DESC, id DESC
        LIMIT 1
        """,
        (student_id, task["subject"], task["topic"]),
    ).fetchone()

    if latest_record is not None:
        conn.execute(
            """
            UPDATE learning_records
            SET revision_count = revision_count + 1, date = ?
            WHERE id = ? AND student_id = ?
            """,
            (today_str, latest_record["id"], student_id),
        )

    conn.commit()
    conn.close()

    flash(
        f"Marked '{task['topic']}' revision as completed! Your revision count and AI predictions are updated.",
        "success",
    )
    return redirect(url_for("dashboard"))


# Logout route ("/logout")
@app.route("/logout")
def logout():
    # Clear all saved login details from the session.
    session.clear()
    flash("You have been logged out successfully.", "info")
    return redirect(url_for("login"))


@app.errorhandler(404)
def page_not_found(error):
    return (
        render_template(
            "error.html",
            error_code=404,
            error_title="Page Not Found",
            error_message="The page you requested does not exist in MindKeep AI.",
        ),
        404,
    )


@app.errorhandler(405)
def method_not_allowed(error):
    return (
        render_template(
            "error.html",
            error_code=405,
            error_title="Action Not Allowed",
            error_message="Please use the dashboard buttons instead of opening that action URL directly.",
        ),
        405,
    )


# Start the Flask development server on port 5000.
if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
