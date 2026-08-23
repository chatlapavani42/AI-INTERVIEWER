"""
Comprehensive Unit & Integration Test Suite for AI Interviewer.
Validates all backend models, Explainable AI (XAI) question validator,
parsers, analyzers, scoring engine, and Flask routes.
"""

import os
import json
import unittest
from app import app, init_db, get_db_connection
from models.resume_parser import parse_resume
from models.question_gen import (
    generate_questions_for_topic,
    generate_questions_for_resume,
    get_next_question
)
from models.question_validator import validate_question, extract_keywords_with_spacy
from models.speech_analyzer import analyze_speech, count_filler_words
from models.content_analyzer import analyze_content_relevance, compute_tfidf_cosine_similarity
from models.video_analyzer import analyze_video
from models.scoring import calculate_interview_scores, calculate_communication_score


class TestAIInterviewer(unittest.TestCase):

    def setUp(self):
        self.app = app
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()
        init_db()

    # ---------------------------------------------------------
    # XAI Question Validator Tests
    # ---------------------------------------------------------

    def test_xai_question_validator(self):
        """Test Explainable AI (XAI) question validation."""
        # 1. Valid Python Question
        py_q = "Explain the Global Interpreter Lock (GIL) and its impact on Python multithreading."
        val_py = validate_question(py_q, "Python")
        self.assertTrue(val_py["is_valid"])
        self.assertGreaterEqual(val_py["relevance_score"], 80)
        self.assertEqual(val_py["confidence"], "High")
        self.assertTrue(any(kw in ["Python", "GIL", "Threading"] for kw in val_py["matched_keywords"]))
        self.assertIn("High alignment", val_py["explanation"])

        # 2. Valid Resume Question
        sample_profile = {
            "name": "Alex Rivera",
            "skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "AWS"],
            "primary_domain": "Python Backend Engineering"
        }
        resume_q = "How do you handle asynchronous request pooling in FastAPI with PostgreSQL databases?"
        val_resume = validate_question(resume_q, sample_profile["skills"], resume_profile=sample_profile)
        self.assertTrue(val_resume["is_valid"])
        self.assertGreaterEqual(val_resume["relevance_score"], 80)
        self.assertTrue(any("FastAPI" in kw or "PostgreSQL" in kw or "Python" in kw for kw in val_resume["matched_keywords"]))

        # 3. Off-Topic / Irrelevant Question (Should be rejected with score < 60)
        irrelevant_q = "What is the best temperature to bake a chocolate sourdough bread in an oven?"
        val_irrelevant = validate_question(irrelevant_q, "Python Backend Engineering")
        self.assertFalse(val_irrelevant["is_valid"])
        self.assertLess(val_irrelevant["relevance_score"], 60)
        self.assertEqual(val_irrelevant["confidence"], "Low")
        self.assertIn("Low alignment", val_irrelevant["explanation"])

        print("[PASS] XAI Question Validator test passed.")

    # ---------------------------------------------------------
    # Model Tests
    # ---------------------------------------------------------

    def test_resume_parser(self):
        """Test resume parsing with sample txt resumes."""
        sample_path = os.path.join(os.path.dirname(__file__), "sample_data", "resumes", "resume_python_dev.txt")
        profile = parse_resume(sample_path)
        
        self.assertIn("Alex Rivera", profile["name"])
        self.assertIn("Python", profile["skills"])
        self.assertIn("FastAPI", profile["skills"])
        self.assertIn("PostgreSQL", profile["skills"])
        self.assertGreaterEqual(profile["experience_years"], 5)
        self.assertEqual(profile["primary_domain"], "Python Backend Engineering")
        print("[PASS] Resume parser test passed.")

    def test_question_generator(self):
        """Test topic and resume question generation with embedded XAI validation."""
        py_questions = generate_questions_for_topic("Python", count=4)
        self.assertGreaterEqual(len(py_questions), 4)
        for q in py_questions:
            self.assertTrue(q.get("is_valid", False))
            self.assertGreaterEqual(q.get("validation_score", 0), 60)
            self.assertTrue(q.get("validation_explanation"))

        # Test resume matching
        dummy_profile = {
            "name": "Alex",
            "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
            "primary_domain": "Python Backend"
        }
        res_questions = generate_questions_for_resume(dummy_profile, count=4)
        self.assertGreaterEqual(len(res_questions), 4)
        for q in res_questions:
            self.assertTrue(q.get("is_valid", False))
            self.assertGreaterEqual(q.get("validation_score", 0), 60)

        # Test next question cycling
        next_q = get_next_question("SQL", 3, [])
        self.assertIsNotNone(next_q)
        self.assertTrue(next_q.get("is_valid", False))
        print("[PASS] Question generator test passed.")

    def test_speech_analyzer(self):
        """Test filler words detection and speech metrics."""
        sample_speech = (
            "Well, um, basically in Python, like, mutable objects can be modified in place, "
            "you know, whereas immutable objects like tuples cannot be altered after creation. "
            "Actually, this affects function arguments because Python uses pass-by-assignment."
        )
        fillers = count_filler_words(sample_speech)
        self.assertGreater(fillers["total_fillers"], 3)
        self.assertIn("um", fillers["breakdown"])
        self.assertIn("like", fillers["breakdown"])

        # Test speech analysis calculation
        result = analyze_speech(None, transcript_override=sample_speech)
        self.assertGreater(result["word_count"], 20)
        self.assertGreater(result["fluency_score"], 0)
        print("[PASS] Speech analyzer test passed.")

    def test_content_analyzer(self):
        """Test semantic relevance and keyword coverage."""
        question = "Can you explain the difference between mutable and immutable types in Python?"
        answer = "In Python, lists and dictionaries are mutable, while tuples and strings are immutable. When passed into functions, mutating a list changes the original object."
        keywords = ["list", "tuple", "dict", "mutation", "reference"]

        relevance = analyze_content_relevance(question, answer, expected_keywords=keywords)
        self.assertGreaterEqual(relevance["relevance_score"], 60)
        self.assertGreater(len(relevance["keyword_coverage"]["covered"]), 0)
        print("[PASS] Content analyzer test passed.")

    def test_scoring_engine(self):
        """Test composite scoring calculation."""
        simulated_answers = [
            {
                "question_text": "Explain Python GIL",
                "category": "Concurrency",
                "difficulty": "Hard",
                "speech_data": {
                    "transcript": "The Global Interpreter Lock ensures only one thread executes Python bytecode at once. This impacts CPU-bound multithreading, making multiprocessing preferable.",
                    "wpm": 140.0,
                    "fluency_score": 85,
                    "filler_words_count": 1,
                    "filler_breakdown": {"um": 1},
                    "duration_seconds": 35.0,
                    "word_count": 24
                },
                "relevance_data": {
                    "relevance_score": 90,
                    "keyword_coverage": {"covered": ["gil", "thread", "multiprocessing"], "missing": []},
                    "feedback": "Strong technical explanation."
                },
                "video_data": {
                    "eye_contact_percentage": 80.0,
                    "engagement_score": 85
                }
            }
        ]

        scores = calculate_interview_scores(simulated_answers)
        self.assertGreater(scores["overall_score"], 70)
        self.assertIn("relevance", scores["category_scores"])
        self.assertIn("fluency", scores["category_scores"])
        self.assertIn("communication", scores["category_scores"])
        self.assertIn("engagement", scores["category_scores"])
        self.assertGreater(len(scores["strengths"]), 0)
        self.assertGreater(len(scores["improvements"]), 0)
        print("[PASS] Scoring engine test passed.")

    # ---------------------------------------------------------
    # Route & Integration Tests
    # ---------------------------------------------------------

    def test_routes_lifecycle_with_xai(self):
        """Test complete interview flow including XAI question validation via Flask test client."""
        # 1. Landing Page
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)

        # 2. Resume Page
        res = self.client.get("/resume")
        self.assertEqual(res.status_code, 200)

        # 3. Topic Page
        res = self.client.get("/topic")
        self.assertEqual(res.status_code, 200)

        # 4. Start Interview (Topic Mode)
        start_res = self.client.post(
            "/start_interview",
            data=json.dumps({"session_type": "topic", "topic": "Python"}),
            content_type="application/json"
        )
        self.assertEqual(start_res.status_code, 200)
        start_data = json.loads(start_res.data)
        session_id = start_data["session_id"]
        self.assertTrue(session_id)
        self.assertIn("first_question", start_data)
        self.assertIn("validation_score", start_data["first_question"])

        # 5. Interview Chamber View
        chamber_res = self.client.get(f"/interview/{session_id}")
        self.assertEqual(chamber_res.status_code, 200)
        self.assertIn(b"Explainable AI (XAI) Validation", chamber_res.data)

        # 6. Next Question (Submitting answer 1 with XAI fields)
        next_res = self.client.post(
            "/next_question",
            data={
                "session_id": session_id,
                "question_index": "1",
                "question_text": "What is Python GIL?",
                "category": "Concurrency",
                "difficulty": "Hard",
                "expected_keywords": json.dumps(["gil", "threading"]),
                "transcript_fallback": "The GIL locks the interpreter for CPU threads.",
                "validation_score": "90",
                "validation_explanation": "Directly tests Python concurrency internals.",
                "matched_keywords": json.dumps(["Python", "GIL"]),
                "confidence": "High",
                "is_valid": "true"
            }
        )
        self.assertEqual(next_res.status_code, 200)
        next_data = json.loads(next_res.data)
        self.assertEqual(next_data["status"], "success")
        self.assertIn("next_question", next_data)
        self.assertIn("validation_score", next_data["next_question"])

        # 7. End Interview
        end_res = self.client.post(
            "/end_interview",
            data={
                "session_id": session_id,
                "question_index": "2",
                "question_text": "Explain Python Decorators",
                "category": "Advanced Python",
                "difficulty": "Medium",
                "expected_keywords": json.dumps(["wrapper", "callable"]),
                "transcript_fallback": "Decorators wrap functions to add functionality dynamically.",
                "validation_score": "88",
                "validation_explanation": "Tests advanced Python metaprogramming.",
                "matched_keywords": json.dumps(["Python", "Decorators"]),
                "confidence": "High",
                "is_valid": "true"
            }
        )
        self.assertEqual(end_res.status_code, 200)
        end_data = json.loads(end_res.data)
        self.assertEqual(end_data["status"], "completed")

        # 8. Dashboard View with XAI Report Section
        dash_res = self.client.get(f"/dashboard/{session_id}")
        self.assertEqual(dash_res.status_code, 200)
        self.assertIn(b"Question Validation Report", dash_res.data)

        # 9. History Page View
        hist_res = self.client.get("/history")
        self.assertEqual(hist_res.status_code, 200)

        # 10. API Export
        api_res = self.client.get(f"/api/session/{session_id}")
        self.assertEqual(api_res.status_code, 200)
        api_data = json.loads(api_res.data)
        self.assertEqual(api_data["session"]["id"], session_id)
        self.assertGreater(len(api_data["answers"]), 0)

        print("[PASS] All Flask routes & lifecycle tests passed.")


if __name__ == "__main__":
    unittest.main()
