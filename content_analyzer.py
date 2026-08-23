"""
Content Analyzer module.
Evaluates semantic relevance between the interview question and the candidate's answer
using Sentence Transformers (or TF-IDF / semantic vector fallback) and measures
technical keyword coverage.
"""

import re
import math
from typing import Dict, Any, List, Optional

_sentence_model = None


def get_sentence_model():
    """Load SentenceTransformers model lazily."""
    global _sentence_model
    if _sentence_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print("Loading SentenceTransformer 'all-MiniLM-L6-v2'...")
            _sentence_model = SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            print("SentenceTransformers library not installed; using TF-IDF / semantic vector fallback.")
            _sentence_model = False
        except Exception as e:
            print(f"Error loading SentenceTransformer: {e}")
            _sentence_model = False
    return _sentence_model


def compute_tfidf_cosine_similarity(text1: str, text2: str) -> float:
    """Fallback cosine similarity based on word frequencies and n-grams."""
    if not text1.strip() or not text2.strip():
        return 0.0

    def tokenize(text):
        return re.findall(r"\b[a-zA-Z0-9_#\+\.]+\b", text.lower())

    words1 = tokenize(text1)
    words2 = tokenize(text2)

    if not words1 or not words2:
        return 0.0

    # Stop words
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "and", "or", "in", "on", "at",
        "to", "for", "with", "about", "as", "by", "that", "this", "it", "of", "from",
        "you", "can", "how", "what", "why", "when", "where", "explain", "tell", "me"
    }

    filtered1 = [w for w in words1 if w not in stop_words]
    filtered2 = [w for w in words2 if w not in stop_words]

    if not filtered1 or not filtered2:
        return 0.25

    freq1 = {}
    for w in filtered1:
        freq1[w] = freq1.get(w, 0) + 1

    freq2 = {}
    for w in filtered2:
        freq2[w] = freq2.get(w, 0) + 1

    # Vocabulary
    vocab = set(freq1.keys()).union(set(freq2.keys()))
    dot_product = sum(freq1.get(w, 0) * freq2.get(w, 0) for w in vocab)
    norm1 = math.sqrt(sum(v ** 2 for v in freq1.values()))
    norm2 = math.sqrt(sum(v ** 2 for v in freq2.values()))

    if norm1 == 0 or norm2 == 0:
        return 0.0

    raw_sim = dot_product / (norm1 * norm2)
    return max(0.0, min(1.0, raw_sim))


def check_keyword_coverage(answer_text: str, expected_keywords: List[str]) -> Dict[str, Any]:
    """Check how many expected keywords or key concepts are mentioned in the answer."""
    if not expected_keywords or not answer_text:
        return {"covered": [], "missing": expected_keywords or [], "coverage_rate": 0.0}

    ans_lower = " " + answer_text.lower() + " "
    covered = []
    missing = []

    for kw in expected_keywords:
        kw_clean = kw.lower().strip()
        # Check whole word match or substring in answer
        pattern = r"(?<!\w)" + re.escape(kw_clean) + r"(?!\w)"
        if re.search(pattern, ans_lower) or kw_clean in ans_lower:
            covered.append(kw)
        else:
            missing.append(kw)

    coverage_rate = round((len(covered) / max(1, len(expected_keywords))) * 100, 1)
    return {
        "covered": covered,
        "missing": missing,
        "coverage_rate": coverage_rate
    }


def analyze_content_relevance(
    question: str,
    answer_text: str,
    expected_keywords: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Analyzes how relevant, complete, and in-depth the candidate's answer is to the question.
    Returns relevance score (0-100), semantic similarity, keyword coverage, and feedback.
    """
    if not answer_text or len(answer_text.strip()) < 5:
        return {
            "relevance_score": 0,
            "semantic_similarity": 0.0,
            "keyword_coverage": {"covered": [], "missing": expected_keywords or [], "coverage_rate": 0.0},
            "feedback": "No substantive answer provided.",
            "depth_level": "None"
        }

    expected_keywords = expected_keywords or []
    semantic_sim = 0.0

    # 1. Compute Semantic Similarity
    model = get_sentence_model()
    if model:
        try:
            embeddings = model.encode([question, answer_text])
            import numpy as np
            v1, v2 = embeddings[0], embeddings[1]
            cosine = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            semantic_sim = float(max(0.0, min(1.0, (cosine + 1.0) / 2.0)))
        except Exception as e:
            print(f"SentenceTransformer fallback: {e}")
            semantic_sim = compute_tfidf_cosine_similarity(question, answer_text)
    else:
        semantic_sim = compute_tfidf_cosine_similarity(question, answer_text)

    # 2. Check keyword coverage
    kw_info = check_keyword_coverage(answer_text, expected_keywords)
    coverage_rate = kw_info["coverage_rate"]

    # 3. Assess Answer Length / Depth
    word_count = len(re.findall(r"\b\w+\b", answer_text))
    if word_count < 10:
        length_factor = 0.5
        depth_level = "Brief / Incomplete"
    elif word_count < 30:
        length_factor = 0.85
        depth_level = "Adequate"
    elif word_count <= 180:
        length_factor = 1.0
        depth_level = "Comprehensive"
    else:
        length_factor = 0.95
        depth_level = "Very Detailed"

    # 4. Calibrated Relevance Calculation
    if expected_keywords:
        # 50% keyword coverage + 35% semantic sim + 15% depth factor
        raw_score = (coverage_rate * 0.50) + (semantic_sim * 35) + (length_factor * 15)
        # Boost if strong keyword match
        if len(kw_info["covered"]) >= 2:
            raw_score = max(raw_score, 65.0 + (len(kw_info["covered"]) * 6.0))
    else:
        raw_score = (semantic_sim * 80) + (length_factor * 20)

    relevance_score = max(10, min(100, int(round(raw_score))))

    # Feedback generation
    if relevance_score >= 85:
        feedback = "Excellent answer! Directly addressed the core question with strong technical coverage."
    elif relevance_score >= 70:
        feedback = "Good response with relevant points. Expanding on key architecture or edge cases would improve the score."
    elif relevance_score >= 50:
        feedback = "Partially answered the question. Try to mention specific industry terms, algorithms, or examples."
    else:
        feedback = "Off-topic or overly brief answer. Focus closely on the primary concepts asked in the question."

    return {
        "relevance_score": relevance_score,
        "semantic_similarity": round(semantic_sim, 3),
        "keyword_coverage": kw_info,
        "depth_level": depth_level,
        "word_count": word_count,
        "feedback": feedback
    }
