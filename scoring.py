"""
Scoring module for AI Interviewer.
Calculates multidimensional scores (Relevance, Fluency, Communication, Engagement, Overall)
and synthesizes strengths and improvement suggestions.
"""

import re
from typing import List, Dict, Any


def calculate_communication_score(transcript: str, word_count: int) -> Dict[str, Any]:
    """Evaluate vocabulary richness, structure, and communication clarity."""
    if not transcript or word_count < 5:
        return {"score": 30, "vocabulary_richness": 0.0, "sentence_count": 0}

    # Split into sentences
    sentences = [s.strip() for s in re.split(r"[.!?]+", transcript) if s.strip()]
    sentence_count = len(sentences)

    words = re.findall(r"\b[a-zA-Z']+\b", transcript.lower())
    unique_words = set(words)
    ttr = (len(unique_words) / max(1, len(words)))  # Type-Token Ratio (vocabulary diversity)

    # Base score from vocabulary diversity
    base_vocab = min(50, int(ttr * 65))

    # Sentence structure adequacy (5-20 words per sentence is good)
    avg_sentence_len = len(words) / max(1, sentence_count)
    if 8 <= avg_sentence_len <= 22:
        structure_pts = 35
    elif 4 <= avg_sentence_len < 8 or 22 < avg_sentence_len <= 30:
        structure_pts = 25
    else:
        structure_pts = 15

    # Length adequacy
    length_pts = 15 if word_count >= 30 else (10 if word_count >= 15 else 5)

    score = min(100, max(20, base_vocab + structure_pts + length_pts))
    return {
        "score": score,
        "vocabulary_diversity": round(ttr * 100, 1),
        "sentence_count": sentence_count,
        "avg_sentence_length": round(avg_sentence_len, 1)
    }


def generate_strengths_and_improvements(
    relevance_score: int,
    fluency_score: int,
    communication_score: int,
    engagement_score: int,
    avg_wpm: float,
    total_fillers: int,
    eye_contact_pct: float,
    avg_relevance: float
) -> Dict[str, List[str]]:
    """Generate dynamic, actionable strengths and recommendations."""
    strengths = []
    improvements = []

    # Relevance insights
    if relevance_score >= 80:
        strengths.append("High technical precision: Answers directly addressed the interview questions with accurate domain concepts.")
    elif relevance_score >= 65:
        strengths.append("Good contextual understanding: Provided solid foundational knowledge on key subjects.")
    else:
        improvements.append("Strengthen Technical Depth: Structure answers with specific architectural patterns, real-world examples, and trade-offs.")

    # Fluency & WPM insights
    if 120 <= avg_wpm <= 160:
        strengths.append(f"Ideal Speaking Pace: Maintained a confident and steady rhythm ({int(avg_wpm)} WPM).")
    elif avg_wpm > 170:
        improvements.append(f"Pacing: Your speaking rate ({int(avg_wpm)} WPM) was fast. Take deliberate pauses between key points to improve comprehension.")
    elif 0 < avg_wpm < 100:
        improvements.append(f"Pacing & Hesitation: Speaking rate ({int(avg_wpm)} WPM) was hesitant. Practice structuring responses using the STAR method.")

    # Filler words insights
    if total_fillers <= 2:
        strengths.append("Polished Delivery: Minimal to no filler words detected, projecting high professionalism.")
    elif total_fillers > 5:
        improvements.append(f"Filler Words: Detected {total_fillers} filler words ('um', 'like', 'you know'). Replace fillers with brief silent pauses.")

    # Communication insights
    if communication_score >= 80:
        strengths.append("Articulate Expression: Demonstrated rich vocabulary and well-formed sentence structure.")
    elif communication_score < 65:
        improvements.append("Communication Structure: Use clear signposting (e.g., 'First...', 'Furthermore...', 'In summary...') to organize thoughts.")

    # Video / Eye Contact insights
    if eye_contact_pct >= 70:
        strengths.append(f"Commanding Presence: Maintained strong eye contact ({int(eye_contact_pct)}%) with the camera throughout.")
    elif eye_contact_pct < 50:
        improvements.append(f"Eye Contact ({int(eye_contact_pct)}%): Position your camera at eye level and look directly into the camera lens to project confidence.")

    # Guarantees at least 2 strengths and 2 improvements
    if len(strengths) < 2:
        strengths.append("Positive Engagement: Successfully completed all prompt questions within allotted time limits.")
    if len(strengths) < 2:
        strengths.append("Clear Voice Tone: Speech was clearly captured and processed by the audio system.")

    if len(improvements) < 2:
        improvements.append("Quantitative Impact: When explaining past projects, include concrete numbers, metrics, or performance improvements.")
    if len(improvements) < 2:
        improvements.append("Time Management: Aim to deliver a complete answer within 60 to 90 seconds for optimal interview impact.")

    return {
        "strengths": strengths,
        "improvements": improvements
    }


def calculate_interview_scores(answers_data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Computes overall and category scores across all questions in an interview session.
    """
    if not answers_data:
        return {
            "overall_score": 0,
            "category_scores": {
                "relevance": 0,
                "fluency": 0,
                "communication": 0,
                "engagement": 0
            },
            "summary_stats": {
                "total_questions": 0,
                "avg_wpm": 0,
                "total_fillers": 0,
                "avg_eye_contact_pct": 0,
                "total_duration_sec": 0
            },
            "strengths": ["No answers recorded."],
            "improvements": ["Complete at least one question to receive comprehensive AI feedback."],
            "question_breakdown": []
        }

    total_q = len(answers_data)
    relevance_scores = []
    fluency_scores = []
    comm_scores = []
    engagement_scores = []
    wpm_list = []
    total_fillers = 0
    eye_contact_list = []
    total_duration = 0.0

    question_breakdown = []

    for idx, ans in enumerate(answers_data):
        # Extract metrics
        rel_data = ans.get("relevance_data", {})
        speech_data = ans.get("speech_data", {})
        video_data = ans.get("video_data", {})

        q_rel_score = rel_data.get("relevance_score", 50)
        q_flu_score = speech_data.get("fluency_score", 50)
        q_wpm = speech_data.get("wpm", 0.0)
        q_fillers = speech_data.get("filler_words_count", 0)
        q_eye_contact = video_data.get("eye_contact_percentage", 60.0)
        q_eng_score = video_data.get("engagement_score", 60)
        q_transcript = speech_data.get("transcript", "")
        q_word_count = speech_data.get("word_count", 0)
        q_dur = speech_data.get("duration_seconds", 0.0)

        # Communication score
        comm_data = calculate_communication_score(q_transcript, q_word_count)
        q_comm_score = comm_data["score"]

        # Composite question score (0-100)
        q_overall = int(round(
            (q_rel_score * 0.35) +
            (q_flu_score * 0.25) +
            (q_comm_score * 0.20) +
            (q_eng_score * 0.20)
        ))

        relevance_scores.append(q_rel_score)
        fluency_scores.append(q_flu_score)
        comm_scores.append(q_comm_score)
        engagement_scores.append(q_eng_score)
        if q_wpm > 0:
            wpm_list.append(q_wpm)
        total_fillers += q_fillers
        eye_contact_list.append(q_eye_contact)
        total_duration += q_dur

        question_breakdown.append({
            "question_index": idx + 1,
            "question_text": ans.get("question_text", f"Question #{idx + 1}"),
            "category": ans.get("category", "General"),
            "difficulty": ans.get("difficulty", "Medium"),
            "transcript": q_transcript or "[No audio/speech transcribed]",
            "wpm": q_wpm,
            "duration_seconds": q_dur,
            "filler_count": q_fillers,
            "filler_breakdown": speech_data.get("filler_breakdown", {}),
            "eye_contact_percentage": q_eye_contact,
            "keyword_coverage": rel_data.get("keyword_coverage", {}),
            "relevance_score": q_rel_score,
            "fluency_score": q_flu_score,
            "communication_score": q_comm_score,
            "engagement_score": q_eng_score,
            "question_overall_score": q_overall,
            "feedback": rel_data.get("feedback", "Good effort.")
        })

    # Averages
    avg_relevance = int(round(sum(relevance_scores) / total_q))
    avg_fluency = int(round(sum(fluency_scores) / total_q))
    avg_comm = int(round(sum(comm_scores) / total_q))
    avg_engagement = int(round(sum(engagement_scores) / total_q))
    avg_wpm = round(sum(wpm_list) / len(wpm_list), 1) if wpm_list else 0.0
    avg_eye_contact = round(sum(eye_contact_list) / total_q, 1)

    overall_score = int(round(
        (avg_relevance * 0.35) +
        (avg_fluency * 0.25) +
        (avg_comm * 0.20) +
        (avg_engagement * 0.20)
    ))

    # Generate personalized recommendations
    feedback_lists = generate_strengths_and_improvements(
        relevance_score=avg_relevance,
        fluency_score=avg_fluency,
        communication_score=avg_comm,
        engagement_score=avg_engagement,
        avg_wpm=avg_wpm,
        total_fillers=total_fillers,
        eye_contact_pct=avg_eye_contact,
        avg_relevance=avg_relevance
    )

    return {
        "overall_score": overall_score,
        "category_scores": {
            "relevance": avg_relevance,
            "fluency": avg_fluency,
            "communication": avg_comm,
            "engagement": avg_engagement
        },
        "summary_stats": {
            "total_questions": total_q,
            "avg_wpm": avg_wpm,
            "total_fillers": total_fillers,
            "avg_eye_contact_pct": avg_eye_contact,
            "total_duration_sec": round(total_duration, 1)
        },
        "strengths": feedback_lists["strengths"],
        "improvements": feedback_lists["improvements"],
        "question_breakdown": question_breakdown
    }
