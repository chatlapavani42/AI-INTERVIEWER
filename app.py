"""
AI Interviewer - Main Flask Application
Multimodal AI mock interview platform featuring Explainable AI (XAI) question validation,
speech analysis (Whisper), video gaze tracking (OpenCV/MediaPipe), semantic relevance scoring,
and SQLite persistence.
"""

import os
import json
import uuid
import sqlite3
from datetime import datetime
from typing import Dict, Any, List
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename

# Import AI analyzer models
from models.resume_parser import parse_resume
from models.question_gen import (
    generate_questions_for_topic,
    generate_questions_for_resume,
    get_next_question
)
from models.question_validator import validate_question
from models.speech_analyzer import analyze_speech
from models.content_analyzer import analyze_content_relevance
from models.video_analyzer import analyze_video
from models.scoring import calculate_interview_scores

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
DB_PATH = os.path.join(BASE_DIR, "database.db")
SAMPLE_RESUMES_DIR = os.path.join(BASE_DIR, "sample_data", "resumes")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = "ai-interviewer-secret-key-2026"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB max upload


def get_db_connection():
    """Create a connection to SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database tables and run automatic migrations if needed."""
    conn = get_db_connection()
    cursor = conn.cursor()

    # Sessions table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        session_type TEXT NOT NULL,
        topic_or_candidate TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        status TEXT DEFAULT 'in_progress',
        overall_score INTEGER DEFAULT 0,
        relevance_score INTEGER DEFAULT 0,
        fluency_score INTEGER DEFAULT 0,
        communication_score INTEGER DEFAULT 0,
        engagement_score INTEGER DEFAULT 0,
        avg_wpm REAL DEFAULT 0,
        total_fillers INTEGER DEFAULT 0,
        avg_eye_contact REAL DEFAULT 0,
        total_duration REAL DEFAULT 0,
        strengths_json TEXT,
        improvements_json TEXT,
        resume_summary TEXT,
        metadata_json TEXT
    )
    """)

    # Answers table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS answers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        question_index INTEGER NOT NULL,
        question_text TEXT NOT NULL,
        category TEXT,
        difficulty TEXT,
        expected_keywords_json TEXT,
        video_filename TEXT,
        audio_filename TEXT,
        transcript TEXT,
        wpm REAL DEFAULT 0,
        filler_count INTEGER DEFAULT 0,
        filler_breakdown_json TEXT,
        eye_contact_percentage REAL DEFAULT 0,
        relevance_score INTEGER DEFAULT 0,
        fluency_score INTEGER DEFAULT 0,
        communication_score INTEGER DEFAULT 0,
        engagement_score INTEGER DEFAULT 0,
        overall_score INTEGER DEFAULT 0,
        feedback TEXT,
        keyword_coverage_json TEXT,
        duration_seconds REAL DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        question_validation_score INTEGER DEFAULT 0,
        validation_explanation TEXT,
        matched_keywords_json TEXT,
        confidence TEXT DEFAULT 'High',
        is_valid INTEGER DEFAULT 1,
        FOREIGN KEY (session_id) REFERENCES sessions (id)
    )
    """)

    # Migration: Add validation columns to answers if missing in existing database
    existing_columns = [row[1] for row in cursor.execute("PRAGMA table_info(answers)").fetchall()]
    new_cols = [
        ("question_validation_score", "INTEGER DEFAULT 0"),
        ("validation_explanation", "TEXT"),
        ("matched_keywords_json", "TEXT"),
        ("confidence", "TEXT DEFAULT 'High'"),
        ("is_valid", "INTEGER DEFAULT 1")
    ]
    for col_name, col_type in new_cols:
        if col_name not in existing_columns:
            try:
                cursor.execute(f"ALTER TABLE answers ADD COLUMN {col_name} {col_type}")
            except Exception as e:
                print(f"Column migration notice ({col_name}): {e}")

    conn.commit()
    conn.close()
    print("SQLite Database initialized successfully.")


# Initialize DB on application load
init_db()


# ---------------------------------------------------------
# ROUTES
# ---------------------------------------------------------

@app.route("/")
def index():
    """Home landing page."""
    return render_template("index.html")


@app.route("/resume", methods=["GET", "POST"])
def resume():
    """Resume upload and parsing page."""
    if request.method == "POST":
        if "resume_file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        file = request.files["resume_file"]
        if file.filename == "":
            return jsonify({"error": "No file selected"}), 400

        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".pdf", ".txt"]:
            return jsonify({"error": "Only PDF and TXT resumes are supported"}), 400

        filename = secure_filename(f"{uuid.uuid4().hex}_{file.filename}")
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        try:
            profile = parse_resume(file_path)
            profile["filename"] = filename
            return jsonify({"status": "success", "profile": profile})
        except Exception as e:
            return jsonify({"error": f"Failed to parse resume: {str(e)}"}), 500

    return render_template("resume.html")


@app.route("/topic", methods=["GET"])
def topic():
    """Topic selection page."""
    return render_template("topic.html")


@app.route("/sample_resume/<filename>")
def get_sample_resume(filename):
    """Provide sample resumes for quick 1-click testing."""
    safe_name = secure_filename(filename)
    target = os.path.join(SAMPLE_RESUMES_DIR, safe_name)
    if os.path.exists(target):
        with open(target, "r", encoding="utf-8") as f:
            content = f.read()
        return jsonify({"filename": safe_name, "content": content})
    return jsonify({"error": "Sample resume not found"}), 404


@app.route("/start_interview", methods=["POST"])
def start_interview():
    """
    Initializes a new interview session and generates initial XAI-validated questions.
    """
    data = request.get_json() or {}
    session_type = data.get("session_type", "topic")
    topic_name = data.get("topic", "Python")
    resume_data = data.get("resume_profile", None)

    session_id = str(uuid.uuid4())
    topic_or_candidate = topic_name

    if session_type == "resume" and resume_data:
        candidate_name = resume_data.get("name", "Candidate")
        domain = resume_data.get("primary_domain", "Engineering")
        topic_or_candidate = f"{candidate_name} ({domain})"
        questions = generate_questions_for_resume(resume_data, count=5)
        resume_summary = resume_data.get("summary", "")
    else:
        questions = generate_questions_for_topic(topic_name, count=5)
        resume_summary = ""

    # Store session in SQLite
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO sessions (id, session_type, topic_or_candidate, status, resume_summary, metadata_json)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (
        session_id,
        session_type,
        topic_or_candidate,
        "in_progress",
        resume_summary,
        json.dumps({"initial_questions": questions, "resume_data": resume_data})
    ))
    conn.commit()
    conn.close()

    first_q = questions[0] if questions else {
        "id": "q1", "question": "Tell me about your technical background.", "category": "General", "difficulty": "Easy",
        "validation_score": 85, "validation_explanation": "Introductory question establishing technical baseline.",
        "matched_keywords": ["Background"], "confidence": "High", "is_valid": True
    }

    return jsonify({
        "status": "success",
        "session_id": session_id,
        "first_question": first_q,
        "total_initial_questions": len(questions)
    })


@app.route("/interview/<session_id>")
def interview_room(session_id):
    """Interview live room."""
    conn = get_db_connection()
    session = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    conn.close()

    if not session:
        return redirect(url_for("index"))

    metadata = json.loads(session["metadata_json"] or "{}")
    initial_questions = metadata.get("initial_questions", [])

    return render_template(
        "interview.html",
        session_id=session_id,
        session=session,
        initial_questions=initial_questions
    )


@app.route("/next_question", methods=["POST"])
def next_question():
    """
    Receives candidate answer recording, executes multimodal analysis,
    stores record in database with XAI validation data, and returns next validated question.
    """
    session_id = request.form.get("session_id")
    question_idx = int(request.form.get("question_index", 1))
    question_text = request.form.get("question_text", "")
    category = request.form.get("category", "General")
    difficulty = request.form.get("difficulty", "Medium")
    keywords_raw = request.form.get("expected_keywords", "[]")
    text_transcript_fallback = request.form.get("transcript_fallback", "")

    # XAI Question Validation fields
    val_score = int(request.form.get("validation_score", 80))
    val_explanation = request.form.get("validation_explanation", "")
    matched_kws_raw = request.form.get("matched_keywords", "[]")
    confidence = request.form.get("confidence", "High")
    is_valid = 1 if request.form.get("is_valid", "true").lower() == "true" else 0

    try:
        expected_keywords = json.loads(keywords_raw)
    except Exception:
        expected_keywords = []

    try:
        matched_keywords = json.loads(matched_kws_raw) if isinstance(matched_kws_raw, str) else matched_kws_raw
    except Exception:
        matched_keywords = []

    # If validation explanation wasn't sent, compute it dynamically
    if not val_explanation:
        val_data = validate_question(question_text, category, expected_keywords=expected_keywords)
        val_score = val_data["relevance_score"]
        val_explanation = val_data["explanation"]
        matched_keywords = val_data["matched_keywords"]
        confidence = val_data["confidence"]
        is_valid = 1 if val_data["is_valid"] else 0

    # Save uploaded media files
    video_file = request.files.get("video_file")
    audio_file = request.files.get("audio_file")

    video_path = None
    audio_path = None
    video_filename = None
    audio_filename = None

    if video_file and video_file.filename:
        video_filename = secure_filename(f"{session_id}_q{question_idx}_{video_file.filename}")
        video_path = os.path.join(app.config["UPLOAD_FOLDER"], video_filename)
        video_file.save(video_path)

    if audio_file and audio_file.filename:
        audio_filename = secure_filename(f"{session_id}_q{question_idx}_{audio_file.filename}")
        audio_path = os.path.join(app.config["UPLOAD_FOLDER"], audio_filename)
        audio_file.save(audio_path)
    elif video_path:
        audio_path = video_path

    # 1. Speech Analysis (Whisper / WPM / Filler words)
    speech_result = analyze_speech(audio_path, transcript_override=text_transcript_fallback if not audio_path else None)
    transcript = speech_result.get("transcript") or text_transcript_fallback or "[Answer Recorded]"

    # 2. Content Relevance Analysis (Sentence Transformers / TF-IDF)
    relevance_result = analyze_content_relevance(question_text, transcript, expected_keywords)

    # 3. Video Gaze Analysis (OpenCV / MediaPipe)
    video_result = analyze_video(video_path)

    # Compute Individual Question Scores
    q_rel_score = relevance_result.get("relevance_score", 60)
    q_flu_score = speech_result.get("fluency_score", 60)
    q_eng_score = video_result.get("engagement_score", 60)

    from models.scoring import calculate_communication_score
    comm_info = calculate_communication_score(transcript, speech_result.get("word_count", 0))
    q_comm_score = comm_info["score"]

    q_overall = int(round(
        (q_rel_score * 0.35) +
        (q_flu_score * 0.25) +
        (q_comm_score * 0.20) +
        (q_eng_score * 0.20)
    ))

    # Save to SQLite with XAI Validation fields
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO answers (
        session_id, question_index, question_text, category, difficulty,
        expected_keywords_json, video_filename, audio_filename, transcript,
        wpm, filler_count, filler_breakdown_json, eye_contact_percentage,
        relevance_score, fluency_score, communication_score, engagement_score,
        overall_score, feedback, keyword_coverage_json, duration_seconds,
        question_validation_score, validation_explanation, matched_keywords_json, confidence, is_valid
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        session_id,
        question_idx,
        question_text,
        category,
        difficulty,
        json.dumps(expected_keywords),
        video_filename,
        audio_filename,
        transcript,
        speech_result.get("wpm", 0.0),
        speech_result.get("filler_words_count", 0),
        json.dumps(speech_result.get("filler_breakdown", {})),
        video_result.get("eye_contact_percentage", 60.0),
        q_rel_score,
        q_flu_score,
        q_comm_score,
        q_eng_score,
        q_overall,
        relevance_result.get("feedback", ""),
        json.dumps(relevance_result.get("keyword_coverage", {})),
        speech_result.get("duration_seconds", 0.0),
        val_score,
        val_explanation,
        json.dumps(matched_keywords),
        confidence,
        is_valid
    ))
    conn.commit()

    # Determine Next Question
    session = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    all_past_questions = [r["question_text"] for r in conn.execute("SELECT question_text FROM answers WHERE session_id = ?", (session_id,)).fetchall()]
    conn.close()

    metadata = json.loads(session["metadata_json"] or "{}") if session else {}
    initial_questions = metadata.get("initial_questions", [])
    resume_data = metadata.get("resume_data", None)

    if question_idx < len(initial_questions):
        next_q = initial_questions[question_idx]
    else:
        topic_context = session["topic_or_candidate"] if session else "General"
        next_q = get_next_question(topic_context, question_idx, all_past_questions, resume_profile=resume_data)

    return jsonify({
        "status": "success",
        "saved_question_index": question_idx,
        "processed_metrics": {
            "transcript_snippet": transcript[:100] + ("..." if len(transcript) > 100 else ""),
            "wpm": speech_result.get("wpm", 0),
            "filler_count": speech_result.get("filler_words_count", 0),
            "eye_contact_pct": video_result.get("eye_contact_percentage", 0),
            "relevance_score": q_rel_score,
            "overall_score": q_overall
        },
        "next_question": next_q,
        "next_question_index": question_idx + 1
    })


@app.route("/end_interview", methods=["POST"])
def end_interview():
    """
    Finalizes the interview session, synthesizes all metrics,
    and updates database record.
    """
    session_id = request.form.get("session_id")
    if not session_id:
        return jsonify({"error": "Missing session ID"}), 400

    conn = get_db_connection()
    cursor = conn.cursor()

    # Check if there was an answer submitted with the end request
    if "question_text" in request.form and request.form.get("question_text"):
        question_idx = int(request.form.get("question_index", 1))
        question_text = request.form.get("question_text", "")
        category = request.form.get("category", "General")
        difficulty = request.form.get("difficulty", "Medium")
        keywords_raw = request.form.get("expected_keywords", "[]")
        text_transcript_fallback = request.form.get("transcript_fallback", "")

        val_score = int(request.form.get("validation_score", 80))
        val_explanation = request.form.get("validation_explanation", "")
        matched_kws_raw = request.form.get("matched_keywords", "[]")
        confidence = request.form.get("confidence", "High")
        is_valid = 1 if request.form.get("is_valid", "true").lower() == "true" else 0

        try:
            expected_keywords = json.loads(keywords_raw)
        except Exception:
            expected_keywords = []

        try:
            matched_keywords = json.loads(matched_kws_raw) if isinstance(matched_kws_raw, str) else matched_kws_raw
        except Exception:
            matched_keywords = []

        if not val_explanation:
            val_data = validate_question(question_text, category, expected_keywords=expected_keywords)
            val_score = val_data["relevance_score"]
            val_explanation = val_data["explanation"]
            matched_keywords = val_data["matched_keywords"]
            confidence = val_data["confidence"]
            is_valid = 1 if val_data["is_valid"] else 0

        video_file = request.files.get("video_file")
        audio_file = request.files.get("audio_file")
        video_filename = None
        audio_filename = None
        video_path = None
        audio_path = None

        if video_file and video_file.filename:
            video_filename = secure_filename(f"{session_id}_q{question_idx}_{video_file.filename}")
            video_path = os.path.join(app.config["UPLOAD_FOLDER"], video_filename)
            video_file.save(video_path)

        if audio_file and audio_file.filename:
            audio_filename = secure_filename(f"{session_id}_q{question_idx}_{audio_file.filename}")
            audio_path = os.path.join(app.config["UPLOAD_FOLDER"], audio_filename)
            audio_file.save(audio_path)
        elif video_path:
            audio_path = video_path

        speech_result = analyze_speech(audio_path, transcript_override=text_transcript_fallback if not audio_path else None)
        transcript = speech_result.get("transcript") or text_transcript_fallback or "[Answer Recorded]"
        relevance_result = analyze_content_relevance(question_text, transcript, expected_keywords)
        video_result = analyze_video(video_path)

        from models.scoring import calculate_communication_score
        comm_info = calculate_communication_score(transcript, speech_result.get("word_count", 0))

        q_rel = relevance_result.get("relevance_score", 60)
        q_flu = speech_result.get("fluency_score", 60)
        q_comm = comm_info["score"]
        q_eng = video_result.get("engagement_score", 60)
        q_overall = int(round((q_rel * 0.35) + (q_flu * 0.25) + (q_comm * 0.20) + (q_eng * 0.20)))

        cursor.execute("""
        INSERT INTO answers (
            session_id, question_index, question_text, category, difficulty,
            expected_keywords_json, video_filename, audio_filename, transcript,
            wpm, filler_count, filler_breakdown_json, eye_contact_percentage,
            relevance_score, fluency_score, communication_score, engagement_score,
            overall_score, feedback, keyword_coverage_json, duration_seconds,
            question_validation_score, validation_explanation, matched_keywords_json, confidence, is_valid
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session_id, question_idx, question_text, category, difficulty,
            json.dumps(expected_keywords), video_filename, audio_filename, transcript,
            speech_result.get("wpm", 0.0), speech_result.get("filler_words_count", 0),
            json.dumps(speech_result.get("filler_breakdown", {})),
            video_result.get("eye_contact_percentage", 60.0),
            q_rel, q_flu, q_comm, q_eng, q_overall,
            relevance_result.get("feedback", ""),
            json.dumps(relevance_result.get("keyword_coverage", {})),
            speech_result.get("duration_seconds", 0.0),
            val_score, val_explanation, json.dumps(matched_keywords), confidence, is_valid
        ))
        conn.commit()

    # Load all answers for scoring synthesis
    answers_rows = cursor.execute("SELECT * FROM answers WHERE session_id = ? ORDER BY question_index ASC", (session_id,)).fetchall()

    prepared_answers_data = []
    for row in answers_rows:
        prepared_answers_data.append({
            "question_text": row["question_text"],
            "category": row["category"],
            "difficulty": row["difficulty"],
            "speech_data": {
                "transcript": row["transcript"],
                "wpm": row["wpm"],
                "fluency_score": row["fluency_score"],
                "filler_words_count": row["filler_count"],
                "filler_breakdown": json.loads(row["filler_breakdown_json"] or "{}"),
                "duration_seconds": row["duration_seconds"],
                "word_count": len(row["transcript"].split()) if row["transcript"] else 0
            },
            "relevance_data": {
                "relevance_score": row["relevance_score"],
                "keyword_coverage": json.loads(row["keyword_coverage_json"] or "{}"),
                "feedback": row["feedback"]
            },
            "video_data": {
                "eye_contact_percentage": row["eye_contact_percentage"],
                "engagement_score": row["engagement_score"]
            }
        })

    final_scores = calculate_interview_scores(prepared_answers_data)
    cat_scores = final_scores["category_scores"]
    stats = final_scores["summary_stats"]

    # Update session in DB
    cursor.execute("""
    UPDATE sessions SET
        status = 'completed',
        overall_score = ?,
        relevance_score = ?,
        fluency_score = ?,
        communication_score = ?,
        engagement_score = ?,
        avg_wpm = ?,
        total_fillers = ?,
        avg_eye_contact = ?,
        total_duration = ?,
        strengths_json = ?,
        improvements_json = ?
    WHERE id = ?
    """, (
        final_scores["overall_score"],
        cat_scores["relevance"],
        cat_scores["fluency"],
        cat_scores["communication"],
        cat_scores["engagement"],
        stats["avg_wpm"],
        stats["total_fillers"],
        stats["avg_eye_contact_pct"],
        stats["total_duration_sec"],
        json.dumps(final_scores["strengths"]),
        json.dumps(final_scores["improvements"]),
        session_id
    ))
    conn.commit()
    conn.close()

    return jsonify({
        "status": "completed",
        "redirect_url": url_for("dashboard", session_id=session_id)
    })


@app.route("/dashboard/<session_id>")
def dashboard(session_id):
    """Comprehensive performance dashboard with Explainable AI Question Validation Report."""
    conn = get_db_connection()
    session = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    answers = conn.execute("SELECT * FROM answers WHERE session_id = ? ORDER BY question_index ASC", (session_id,)).fetchall()
    conn.close()

    if not session:
        return redirect(url_for("index"))

    strengths = json.loads(session["strengths_json"] or "[]")
    improvements = json.loads(session["improvements_json"] or "[]")

    formatted_answers = []
    for a in answers:
        kw_cov = json.loads(a["keyword_coverage_json"] or "{}")
        fillers = json.loads(a["filler_breakdown_json"] or "{}")
        matched_kws = json.loads(a["matched_keywords_json"] or "[]") if "matched_keywords_json" in a.keys() else []
        
        # Validation score fallback
        v_score = a["question_validation_score"] if "question_validation_score" in a.keys() and a["question_validation_score"] else 85
        v_exp = a["validation_explanation"] if "validation_explanation" in a.keys() and a["validation_explanation"] else "Validated against target domain competencies."
        v_conf = a["confidence"] if "confidence" in a.keys() and a["confidence"] else "High"
        v_valid = bool(a["is_valid"]) if "is_valid" in a.keys() else True

        formatted_answers.append({
            "index": a["question_index"],
            "question": a["question_text"],
            "category": a["category"],
            "difficulty": a["difficulty"],
            "transcript": a["transcript"],
            "wpm": a["wpm"],
            "fillers": a["filler_count"],
            "filler_breakdown": fillers,
            "eye_contact": a["eye_contact_percentage"],
            "relevance_score": a["relevance_score"],
            "fluency_score": a["fluency_score"],
            "communication_score": a["communication_score"],
            "engagement_score": a["engagement_score"],
            "overall_score": a["overall_score"],
            "feedback": a["feedback"],
            "covered_keywords": kw_cov.get("covered", []),
            "missing_keywords": kw_cov.get("missing", []),
            "duration": round(a["duration_seconds"], 1),
            # XAI Question Validation Fields
            "validation_score": v_score,
            "validation_explanation": v_exp,
            "matched_keywords": matched_kws,
            "confidence": v_conf,
            "is_valid": v_valid
        })

    return render_template(
        "dashboard.html",
        session=session,
        strengths=strengths,
        improvements=improvements,
        answers=formatted_answers
    )


@app.route("/view_report/<session_id>")
def view_report(session_id):
    """Alias for viewing specific interview report."""
    return redirect(url_for("dashboard", session_id=session_id))


@app.route("/history")
def history():
    """View past interviews history."""
    conn = get_db_connection()
    sessions = conn.execute("""
    SELECT s.*, 
           COUNT(a.id) as questions_answered
    FROM sessions s
    LEFT JOIN answers a ON s.id = a.session_id
    GROUP BY s.id
    ORDER BY s.created_at DESC
    """).fetchall()
    conn.close()

    return render_template("history.html", sessions=sessions)


@app.route("/api/session/<session_id>")
def api_session(session_id):
    """Export session report as JSON including XAI validation data."""
    conn = get_db_connection()
    session = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    answers = conn.execute("SELECT * FROM answers WHERE session_id = ? ORDER BY question_index ASC", (session_id,)).fetchall()
    conn.close()

    if not session:
        return jsonify({"error": "Session not found"}), 404

    return jsonify({
        "session": dict(session),
        "strengths": json.loads(session["strengths_json"] or "[]"),
        "improvements": json.loads(session["improvements_json"] or "[]"),
        "answers": [dict(a) for a in answers]
    })


@app.route("/uploads/<filename>")
def serve_upload(filename):
    """Serve uploaded media files."""
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    print("=" * 60)
    print("AI Interviewer with XAI is starting on http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=True)
