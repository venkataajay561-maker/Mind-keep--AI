"""
ml_model.py - AI Knowledge Retention Predictor for MindKeep AI.

Uses Scikit-learn (StandardScaler + Ridge Regression) to predict how much
knowledge (0% to 100%) a logged-in student is likely to retain based on:
  1. Study time (minutes)
  2. Quiz score (0-100)
  3. Revision count
  4. Days passed since the study session
"""

from datetime import datetime, timedelta
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Minimum number of repeat-topic follow-up sessions needed to train a model
# purely on the logged-in student's own historical outcomes.
MIN_PERSONAL_FOLLOWUPS = 3

# Starter baseline dataset used ONLY when a student does not yet have enough
# personal follow-up history. Each row is:
# [study_time_minutes, quiz_score, revision_count, days_since_study]
BASELINE_FEATURES = np.array(
    [
        [15, 35, 0, 14],
        [20, 42, 0, 10],
        [25, 48, 0, 12],
        [30, 50, 0, 9],
        [20, 55, 1, 14],
        [35, 60, 0, 7],
        [40, 65, 0, 10],
        [30, 40, 1, 5],
        [45, 70, 1, 7],
        [50, 72, 1, 5],
        [60, 75, 1, 4],
        [45, 62, 2, 6],
        [55, 78, 2, 5],
        [60, 82, 2, 4],
        [75, 85, 2, 3],
        [90, 90, 3, 2],
        [60, 88, 3, 1],
        [45, 92, 2, 1],
        [80, 95, 4, 1],
        [30, 80, 0, 15],
        [40, 75, 0, 18],
        [25, 30, 0, 5],
        [50, 68, 2, 8],
        [70, 84, 3, 6],
    ],
    dtype=float,
)

# Corresponding observed retention percentages (0-100) for the baseline examples.
BASELINE_TARGETS = np.array(
    [
        18,
        24,
        28,
        33,
        36,
        44,
        42,
        39,
        61,
        66,
        72,
        63,
        76,
        81,
        85,
        92,
        93,
        89,
        96,
        46,
        37,
        25,
        64,
        84,
    ],
    dtype=float,
)


def categorize_retention(retention_percent):
    """
    Categorize retention percentage strictly as:
      - Low (0-40%)
      - Medium (41-70%)
      - High (71-100%)
    """
    score = int(round(retention_percent))
    if score <= 40:
        return "Low"
    if score <= 70:
        return "Medium"
    return "High"


def categorize_forgetting_risk(risk_percent):
    """
    Classify forgetting risk percentage strictly as:
      - Low Risk (0-30%)
      - Medium Risk (31-60%)
      - High Risk (61-100%)
    """
    score = int(round(risk_percent))
    if score <= 30:
        return "Low Risk"
    if score <= 60:
        return "Medium Risk"
    return "High Risk"


def _parse_days_between(older_date_str, newer_date_str):
    """Return whole days between two YYYY-MM-DD dates (minimum 0)."""
    try:
        d1 = datetime.strptime(older_date_str, "%Y-%m-%d").date()
        d2 = datetime.strptime(newer_date_str, "%Y-%m-%d").date()
        return max(0, (d2 - d1).days)
    except (TypeError, ValueError):
        return 0


def _build_personal_training_data(records):
    """
    Build real supervised training pairs from the student's own repeat sessions.
    When a student studies the same subject+topic again later, the earlier session's
    features predict the later session's quiz score as a real retention outcome.
    """
    grouped = {}
    # Sort oldest first so we can link earlier sessions to later follow-up quizzes.
    chronological = sorted(records, key=lambda r: (r["date"], r["id"]))
    for row in chronological:
        key = (row["subject"].strip().lower(), row["topic"].strip().lower())
        grouped.setdefault(key, []).append(row)

    features = []
    targets = []
    for topic_sessions in grouped.values():
        if len(topic_sessions) < 2:
            continue
        for i in range(len(topic_sessions) - 1):
            prev_row = topic_sessions[i]
            next_row = topic_sessions[i + 1]
            days_gap = _parse_days_between(prev_row["date"], next_row["date"])
            features.append(
                [
                    float(prev_row["study_time"]),
                    float(prev_row["quiz_score"]),
                    float(prev_row["revision_count"]),
                    float(days_gap),
                ]
            )
            targets.append(float(next_row["quiz_score"]))

    if not features:
        return None, None
    return np.array(features, dtype=float), np.array(targets, dtype=float)


def _train_retention_model(records):
    """
    Train a Scikit-learn Ridge Regression pipeline.
    Uses the student's own follow-up history if enough exists; otherwise uses
    the starter baseline dataset and reports that honestly.
    """
    personal_x, personal_y = _build_personal_training_data(records)
    personal_pairs_count = 0 if personal_x is None else len(personal_x)

    # Create a Scikit-learn pipeline: scale features first, then fit Ridge regression.
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0)),
        ]
    )

    if personal_x is not None and personal_pairs_count >= MIN_PERSONAL_FOLLOWUPS:
        model.fit(personal_x, personal_y)
        mae = None
        if personal_pairs_count >= 4:
            preds = np.clip(model.predict(personal_x), 0, 100)
            mae = round(float(mean_absolute_error(personal_y, preds)), 1)
        return model, {
            "mode": "personalized",
            "mode_label": "Personalized Scikit-learn Model",
            "personal_pairs": personal_pairs_count,
            "mae": mae,
            "explanation": (
                f"Trained directly on {personal_pairs_count} repeat-topic follow-up "
                "sessions from your own study history."
            ),
        }

    # Insufficient personal follow-up history: fit on the starter baseline dataset.
    model.fit(BASELINE_FEATURES, BASELINE_TARGETS)
    return model, {
        "mode": "baseline",
        "mode_label": "Baseline Scikit-learn Model (Starter Dataset)",
        "personal_pairs": personal_pairs_count,
        "mae": None,
        "explanation": (
            f"You have {personal_pairs_count} of {MIN_PERSONAL_FOLLOWUPS} repeat-topic "
            "follow-up sessions needed for personal model training. Using our starter "
            "study dataset with Scikit-learn Ridge Regression until you log more repeat sessions."
        ),
    }


def _generate_recommendations(predicted_records, overall_retention, overall_category):
    """Create personalized study recommendations based strictly on this student's data."""
    if not predicted_records:
        return []

    recommendations = []

    # 1. Prioritize Low-retention (0-40%) topics first.
    low_topics = [r for r in predicted_records if r["retention_category"] == "Low"]
    medium_topics = [r for r in predicted_records if r["retention_category"] == "Medium"]

    for item in sorted(low_topics, key=lambda r: r["predicted_retention"])[:3]:
        reasons = []
        if item["quiz_score"] < 55:
            reasons.append(f"quiz score is {item['quiz_score']}%")
        if item["revision_count"] == 0:
            reasons.append("0 revisions logged")
        if item["days_since_study"] >= 5:
            reasons.append(f"{item['days_since_study']} days since last study")
        reason_text = ", ".join(reasons) if reasons else "predicted retention is in the Low range"
        recommendations.append(
            {
                "priority": "High Priority",
                "badge_class": "low",
                "title": f"Revise {item['subject']}: {item['topic']} immediately",
                "detail": (
                    f"Predicted retention is {item['predicted_retention']}% ({reason_text}). "
                    "Spend 30–40 focused minutes reviewing notes and retake a short quiz."
                ),
            }
        )

    # 2. Highlight Medium-retention (41-70%) topics if there is room.
    for item in sorted(medium_topics, key=lambda r: r["predicted_retention"])[:2]:
        recommendations.append(
            {
                "priority": "Medium Priority",
                "badge_class": "medium",
                "title": f"Schedule a quick refresher for {item['subject']}: {item['topic']}",
                "detail": (
                    f"Predicted retention is {item['predicted_retention']}%. "
                    "A 20-minute active recall session can move this topic above 70%."
                ),
            }
        )

    # 3. Analyze overall study habits for this student.
    avg_study_time = sum(r["study_time"] for r in predicted_records) / len(predicted_records)
    zero_rev_count = sum(1 for r in predicted_records if r["revision_count"] == 0)

    if avg_study_time < 30:
        recommendations.append(
            {
                "priority": "Study Habit Tip",
                "badge_class": "medium",
                "title": "Increase your average session length",
                "detail": (
                    f"Your average session is {round(avg_study_time, 1)} minutes. "
                    "Aim for 30–45 minute blocks per topic for stronger memory encoding."
                ),
            }
        )

    if zero_rev_count > 0:
        recommendations.append(
            {
                "priority": "Spaced Repetition Tip",
                "badge_class": "medium",
                "title": f"Add a first revision to {zero_rev_count} unrevised record(s)",
                "detail": (
                    "Topics without any revisions lose retention fastest. Revisit each "
                    "new topic within 2–3 days and log your updated revision count."
                ),
            }
        )

    if overall_category == "High" and not low_topics:
        recommendations.append(
            {
                "priority": "Keep It Up",
                "badge_class": "high",
                "title": "Strong overall retention!",
                "detail": (
                    f"Your average predicted retention is {overall_retention}% (High). "
                    "Maintain your progress with light weekly reviews."
                ),
            }
        )

    return recommendations


def _build_topic_risk_recommendation(
    risk_level, quiz_score, study_time, revision_count, days_since_study
):
    """Build a clear, beginner-friendly revision suggestion for a topic's risk level."""
    reasons = []
    if days_since_study >= 7:
        reasons.append(f"not revised in {days_since_study} days")
    elif days_since_study >= 3 and revision_count == 0:
        reasons.append(f"{days_since_study} days since study with 0 revisions")
    if quiz_score < 50:
        reasons.append(f"low quiz score ({quiz_score}%)")
    if study_time < 25:
        reasons.append(f"short study time ({int(study_time)} mins)")

    reason_suffix = f" ({', '.join(reasons)})" if reasons else ""

    if risk_level == "High Risk":
        return (
            f"Revise immediately{reason_suffix}: Spend 30–40 focused minutes "
            "reviewing key notes and solve practice questions today."
        )
    if risk_level == "Medium Risk":
        return (
            f"Revise soon{reason_suffix}: Schedule a 20-minute active recall "
            "review within the next 1–2 days to strengthen memory."
        )
    if quiz_score < 75:
        return (
            "Regular revision: Your memory risk is currently low, so keep a "
            "weekly review habit and practice a few questions to lift your quiz score."
        )
    return (
        "Regular revision: You remember this topic well. Continue light "
        "weekly reviews to keep it fresh."
    )


def detect_forgetting_risks(predicted_records):
    """
    Analyze predicted learning records by topic to detect forgetting risk.

    Groups multiple sessions of the same (subject, topic) so each topic appears
    once using its most recent session date, quiz score, and AI retention score.
    """
    if not predicted_records:
        return [], {"High Risk": 0, "Medium Risk": 0, "Low Risk": 0}, 0

    latest_by_topic = {}
    # Iterate oldest-to-newest so later entries overwrite with the latest study state.
    chronological = sorted(predicted_records, key=lambda r: (r["date"], r["id"]))
    for item in chronological:
        key = (item["subject"].strip().lower(), item["topic"].strip().lower())
        latest_by_topic[key] = item

    risk_items = []
    risk_counts = {"High Risk": 0, "Medium Risk": 0, "Low Risk": 0}
    stale_topics_count = 0

    for item in latest_by_topic.values():
        days_since = int(item["days_since_study"])
        revision_count = int(item["revision_count"])
        quiz_score = float(item["quiz_score"])
        study_time = float(item["study_time"])
        predicted_retention = int(item["predicted_retention"])

        # Base forgetting risk comes directly from the Scikit-learn retention prediction.
        base_risk = 100 - predicted_retention

        # Add a transparent inactivity adjustment if a topic has gone unrevised too long.
        is_stale = days_since >= 7 or (days_since >= 4 and revision_count == 0)
        inactivity_bonus = 10 if (days_since >= 7 and revision_count <= 1) else 0
        if is_stale:
            stale_topics_count += 1

        forgetting_risk = int(round(min(100, max(0, base_risk + inactivity_bonus))))
        risk_level = categorize_forgetting_risk(forgetting_risk)
        risk_counts[risk_level] += 1

        if risk_level == "High Risk":
            risk_css = "high"
        elif risk_level == "Medium Risk":
            risk_css = "medium"
        else:
            risk_css = "low"

        if days_since == 0:
            days_label = "Today"
        elif days_since == 1:
            days_label = "1 day ago"
        else:
            days_label = f"{days_since} days ago"

        risk_items.append(
            {
                "subject": item["subject"],
                "topic": item["topic"],
                "last_studied_date": item["date"],
                "days_since_study": days_since,
                "days_label": days_label,
                "quiz_score": round(quiz_score, 1),
                "revision_count": revision_count,
                "predicted_retention": predicted_retention,
                "forgetting_risk": forgetting_risk,
                "risk_level": risk_level,
                "risk_css": risk_css,
                "is_stale": is_stale,
                "recommendation": _build_topic_risk_recommendation(
                    risk_level, quiz_score, study_time, revision_count, days_since
                ),
            }
        )

    # Sort highest forgetting risk first so urgent topics appear at the top.
    risk_items.sort(
        key=lambda r: (r["forgetting_risk"], r["days_since_study"]), reverse=True
    )
    return risk_items, risk_counts, stale_topics_count


def build_revision_plan(forgetting_risks, reference_date=None):
    """
    Create personalized revision schedule recommendations from forgetting risk results.

    Rules:
      - High Risk (61-100%): High priority, recommended for today.
      - Medium Risk (31-60%): Medium priority, recommended today if unrevised/low score,
        otherwise scheduled 2 days ahead.
      - Low Risk (0-30%): Skip scheduling unnecessary revisions.
    """
    if not forgetting_risks:
        return []

    today = reference_date if reference_date is not None else datetime.now().date()
    today_str = today.strftime("%Y-%m-%d")
    two_days_str = (today + timedelta(days=2)).strftime("%Y-%m-%d")

    plan = []
    for item in forgetting_risks:
        risk_level = item["risk_level"]
        if risk_level == "Low Risk":
            # Avoid scheduling unnecessary revisions for topics with low forgetting risk.
            continue

        if risk_level == "High Risk":
            priority = "High"
            recommended_date = today_str
        else:
            priority = "Medium"
            if int(item["days_since_study"]) >= 4 or float(item["quiz_score"]) < 60:
                recommended_date = today_str
            else:
                recommended_date = two_days_str

        plan.append(
            {
                "subject": item["subject"],
                "topic": item["topic"],
                "risk_level": risk_level,
                "forgetting_risk": int(item["forgetting_risk"]),
                "retention_score": int(item["predicted_retention"]),
                "priority": priority,
                "recommended_date": recommended_date,
            }
        )

    return plan


def build_learning_analytics(
    predicted_records, forgetting_risks, risk_counts, planner
):
    """
    Build real, non-fake chart data and personalized insights strictly from the
    logged-in student's learning records, AI predictions, and revision tasks.
    """
    completed_count = len(planner["completed_tasks"])
    pending_count = len(planner["today_tasks"]) + len(planner["upcoming_tasks"])

    if not predicted_records:
        return {
            "has_records": False,
            "has_trend_data": False,
            "has_revision_data": (completed_count + pending_count) > 0,
            "insights": [
                {
                    "label": "Insufficient Data",
                    "badge": "info",
                    "text": (
                        "No learning records found yet. Save your first subject, topic, "
                        "study time, and quiz score to unlock charts and personalized insights."
                    ),
                }
            ],
            "chart_data": {
                "learning_progress": {"labels": [], "scores": []},
                "knowledge_retention": {"labels": [], "scores": [], "categories": []},
                "forgetting_risk": [0, 0, 0],
                "study_activity": {"labels": [], "minutes": []},
                "revision_progress": [completed_count, pending_count],
            },
        }

    # Sort chronologically for time-series charts (Learning Progress & Study Activity).
    chronological = sorted(predicted_records, key=lambda r: (r["date"], r["id"]))

    progress_labels = []
    progress_scores = []
    study_by_date = {}

    for row in chronological:
        short_topic = (
            row["topic"] if len(row["topic"]) <= 18 else row["topic"][:15] + "..."
        )
        progress_labels.append(f"{row['date']} ({short_topic})")
        progress_scores.append(round(float(row["quiz_score"]), 1))

        study_date = row["date"]
        study_by_date[study_date] = round(
            study_by_date.get(study_date, 0.0) + float(row["study_time"]), 1
        )

    study_dates = list(study_by_date.keys())
    study_minutes = [study_by_date[d] for d in study_dates]

    # Topic-level retention percentages from forgetting_risks (1 row per unique topic).
    retention_ordered = sorted(
        forgetting_risks, key=lambda item: item["predicted_retention"]
    )
    retention_labels = [item["topic"] for item in retention_ordered]
    retention_scores = [int(item["predicted_retention"]) for item in retention_ordered]
    retention_categories = [
        categorize_retention(item["predicted_retention"]) for item in retention_ordered
    ]

    # Build genuine personalized insights from actual student data.
    insights = []

    # 1. Highest quiz score topic
    best_record = max(chronological, key=lambda r: (float(r["quiz_score"]), r["id"]))
    insights.append(
        {
            "label": "Top Quiz Score",
            "badge": "high",
            "text": (
                f"Your highest quiz score is {round(float(best_record['quiz_score']), 1)}% "
                f"in {best_record['subject']}: {best_record['topic']}."
            ),
        }
    )

    # 2. Lowest retention topic
    if len(retention_ordered) == 1:
        only_topic = retention_ordered[0]
        insights.append(
            {
                "label": "Retention Snapshot",
                "badge": "info",
                "text": (
                    f"Only 1 topic recorded so far ({only_topic['topic']} at "
                    f"{only_topic['predicted_retention']}% predicted retention). "
                    "Add more topics to compare retention across subjects."
                ),
            }
        )
    else:
        lowest_topic = retention_ordered[0]
        low_badge = "low" if lowest_topic["predicted_retention"] <= 40 else "medium"
        insights.append(
            {
                "label": "Lowest Retention",
                "badge": low_badge,
                "text": (
                    f"Your lowest predicted retention is {lowest_topic['predicted_retention']}% "
                    f"for {lowest_topic['subject']}: {lowest_topic['topic']}."
                ),
            }
        )

    # 3. Topics requiring immediate revision
    urgent_topics = [
        t for t in forgetting_risks if t["risk_level"] == "High Risk"
    ]
    if urgent_topics:
        urgent_names = ", ".join(f"{t['topic']} ({t['forgetting_risk']}%)" for t in urgent_topics[:3])
        insights.append(
            {
                "label": "Immediate Revision",
                "badge": "low",
                "text": f"Topics needing immediate revision: {urgent_names}.",
            }
        )
    else:
        insights.append(
            {
                "label": "Immediate Revision",
                "badge": "high",
                "text": "None of your topics currently require immediate High-Risk revision.",
            }
        )

    # 4. Quiz performance improvement over time
    has_trend_data = len(chronological) >= 2
    if not has_trend_data:
        insights.append(
            {
                "label": "Quiz Trend",
                "badge": "info",
                "text": (
                    "Insufficient history to measure quiz improvement yet "
                    "(save at least 2 learning records to see your trend)."
                ),
            }
        )
    else:
        first_score = float(chronological[0]["quiz_score"])
        latest_score = float(chronological[-1]["quiz_score"])
        diff = round(latest_score - first_score, 1)
        if diff > 0:
            trend_badge = "high"
            trend_msg = (
                f"Your quiz score improved by +{diff} percentage points "
                f"(from {round(first_score, 1)}% to {round(latest_score, 1)}%)."
            )
        elif diff < 0:
            trend_badge = "low"
            trend_msg = (
                f"Your latest quiz score is {abs(diff)} percentage points lower than your "
                f"first record ({round(first_score, 1)}% vs {round(latest_score, 1)}%). Review weak areas."
            )
        else:
            trend_badge = "medium"
            trend_msg = f"Your quiz performance is steady at {round(latest_score, 1)}%."
        insights.append({"label": "Quiz Trend", "badge": trend_badge, "text": trend_msg})

    # 5. Study habit suggestion based on real averages
    avg_study_time = round(
        sum(float(r["study_time"]) for r in chronological) / len(chronological), 1
    )
    unrevised = sum(1 for r in chronological if int(r["revision_count"]) == 0)
    if avg_study_time < 30:
        habit_text = (
            f"Your average study session is {avg_study_time} minutes. Try 30–45 minute "
            "focused blocks for better long-term memory."
        )
        habit_badge = "medium"
    elif unrevised > 0:
        habit_text = (
            f"Good session length ({avg_study_time} mins avg), but {unrevised} record(s) "
            "still have 0 revisions. Schedule your first revision within 2–3 days."
        )
        habit_badge = "medium"
    else:
        habit_text = (
            f"Consistent study habit: {avg_study_time} mins average per session with "
            "active revisions logged."
        )
        habit_badge = "high"
    insights.append({"label": "Study Habit", "badge": habit_badge, "text": habit_text})

    return {
        "has_records": True,
        "has_trend_data": has_trend_data,
        "has_revision_data": (completed_count + pending_count) > 0,
        "insights": insights,
        "chart_data": {
            "learning_progress": {
                "labels": progress_labels,
                "scores": progress_scores,
            },
            "knowledge_retention": {
                "labels": retention_labels,
                "scores": retention_scores,
                "categories": retention_categories,
            },
            "forgetting_risk": [
                int(risk_counts["Low Risk"]),
                int(risk_counts["Medium Risk"]),
                int(risk_counts["High Risk"]),
            ],
            "study_activity": {
                "labels": study_dates,
                "minutes": study_minutes,
            },
            "revision_progress": [completed_count, pending_count],
        },
    }


def analyze_student_retention(records):
    """
    Predict knowledge retention and detect forgetting risk for the logged-in student.

    Returns a dictionary containing:
      - predicted_records: list of dicts with predicted_retention & retention_category
      - overall_retention: integer percentage (0-100) or None if no records
      - overall_category: "Low", "Medium", "High", or None
      - model_info: honest metadata about how the Scikit-learn model was trained
      - recommendations: personalized study advice for this student
      - forgetting_risks: topic-level forgetting risk items sorted highest risk first
      - risk_counts: counts for High Risk, Medium Risk, and Low Risk topics
      - stale_topics_count: number of topics not revised for a long time
      - has_sufficient_data: True if the student has >= 3 learning records
      - updates: list of (predicted_retention, record_id) to save back to SQLite
    """
    model, model_info = _train_retention_model(records)

    if not records:
        return {
            "predicted_records": [],
            "overall_retention": None,
            "overall_category": None,
            "model_info": model_info,
            "recommendations": [],
            "forgetting_risks": [],
            "risk_counts": {"High Risk": 0, "Medium Risk": 0, "Low Risk": 0},
            "stale_topics_count": 0,
            "has_sufficient_data": False,
            "updates": [],
        }

    today_str = datetime.now().strftime("%Y-%m-%d")
    feature_rows = []
    days_list = []

    for row in records:
        days_since = _parse_days_between(row["date"], today_str)
        days_list.append(days_since)
        study_val = float(row["study_time"]) if np.isfinite(row["study_time"]) else 0.0
        quiz_val = float(row["quiz_score"]) if np.isfinite(row["quiz_score"]) else 0.0
        rev_val = float(row["revision_count"]) if np.isfinite(row["revision_count"]) else 0.0
        feature_rows.append(
            [
                max(0.0, study_val),
                min(100.0, max(0.0, quiz_val)),
                max(0.0, rev_val),
                float(days_since),
            ]
        )

    raw_predictions = model.predict(np.array(feature_rows, dtype=float))

    predicted_records = []
    updates = []
    for row, days_since, raw_pred in zip(records, days_list, raw_predictions):
        # Clamp predictions cleanly to valid 0-100% range.
        retention_pct = int(round(float(np.clip(raw_pred, 0.0, 100.0))))
        category = categorize_retention(retention_pct)

        item = dict(row)
        item["days_since_study"] = days_since
        item["predicted_retention"] = retention_pct
        item["retention_category"] = category
        predicted_records.append(item)
        updates.append((retention_pct, row["id"]))

    overall_retention = int(
        round(sum(r["predicted_retention"] for r in predicted_records) / len(predicted_records))
    )
    overall_category = categorize_retention(overall_retention)
    recommendations = _generate_recommendations(
        predicted_records, overall_retention, overall_category
    )
    forgetting_risks, risk_counts, stale_topics_count = detect_forgetting_risks(
        predicted_records
    )

    return {
        "predicted_records": predicted_records,
        "overall_retention": overall_retention,
        "overall_category": overall_category,
        "model_info": model_info,
        "recommendations": recommendations,
        "forgetting_risks": forgetting_risks,
        "risk_counts": risk_counts,
        "stale_topics_count": stale_topics_count,
        "has_sufficient_data": len(records) >= 3,
        "updates": updates,
    }
