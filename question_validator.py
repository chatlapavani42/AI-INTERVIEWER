"""
Explainable AI (XAI) Question Validator module.
Validates if generated interview questions are strictly relevant to the candidate's resume
or selected topic using spaCy linguistic keyword extraction, semantic matching,
and human-readable XAI rationale generation.
"""

import re
from typing import Dict, Any, List, Optional, Union

# Lazy-loaded spaCy model
_spacy_nlp = None

# Domain concept mappings for topic/skill correlation
DOMAIN_CONCEPT_MAP = {
    "python": [
        "python", "gil", "memory", "decorator", "yield", "generator", "list", "dict",
        "tuple", "mutable", "immutable", "async", "await", "multiprocessing", "threading",
        "oop", "fastapi", "django", "flask", "garbage collection", "reference counting", "pytest"
    ],
    "sql": [
        "sql", "join", "query", "database", "index", "b-tree", "acid", "transaction",
        "having", "where", "group by", "window function", "partition", "normalization",
        "postgresql", "mysql", "sqlite", "table", "schema", "foreign key", "primary key"
    ],
    "javascript": [
        "javascript", "js", "event loop", "closure", "promise", "async", "await", "prototype",
        "hoisting", "var", "let", "const", "call stack", "microtask", "macrotask", "es6",
        "debounce", "throttle", "scope", "callback", "dom", "typescript"
    ],
    "react": [
        "react", "hook", "useeffect", "usememo", "usecallback", "virtual dom", "reconciliation",
        "state", "props", "redux", "context", "jsx", "component", "rendering", "fiber"
    ],
    "machine learning": [
        "machine learning", "deep learning", "nlp", "transformer", "attention", "bias",
        "variance", "overfitting", "underfitting", "precision", "recall", "f1-score",
        "neural network", "tensorflow", "pytorch", "embedding", "loss", "gradient"
    ],
    "general": [
        "experience", "projects", "architecture", "design", "team", "system", "challenge",
        "problem solving", "communication", "scalable", "leadership", "debugging", "impact"
    ]
}


def get_spacy_nlp():
    """Load spaCy model with graceful fallback."""
    global _spacy_nlp
    if _spacy_nlp is None:
        try:
            import spacy
            try:
                _spacy_nlp = spacy.load("en_core_web_sm")
            except Exception:
                # Try loading blank english model
                _spacy_nlp = spacy.blank("en")
        except ImportError:
            _spacy_nlp = False
    return _spacy_nlp


def extract_keywords_with_spacy(text: str) -> List[str]:
    """
    Extract key technical nouns, entities, and linguistic tokens from question text using spaCy.
    """
    if not text:
        return []

    nlp = get_spacy_nlp()
    extracted = []

    if nlp and hasattr(nlp, "pipe"):
        try:
            doc = nlp(text)
            # 1. Noun chunks
            if hasattr(doc, "noun_chunks"):
                for chunk in doc.noun_chunks:
                    clean_chunk = chunk.text.lower().strip()
                    # Filter out short/generic filler phrases
                    if len(clean_chunk) > 2 and clean_chunk not in ["you", "what", "which", "how", "can you", "the difference"]:
                        extracted.append(clean_chunk)

            # 2. Extract technical NOUN, PROPN, and VERB tokens
            for token in doc:
                if token.is_alpha and not token.is_stop and len(token.text) > 2:
                    if hasattr(token, "pos_") and token.pos_ in ["NOUN", "PROPN", "ADJ", "VERB"]:
                        extracted.append(token.lemma_.lower())
                    elif not hasattr(token, "pos_"):
                        extracted.append(token.text.lower())
        except Exception as e:
            print(f"spaCy keyword extraction notice: {e}")

    # Fallback / reinforcement keyword extraction using regex tokenization
    clean_words = re.findall(r"\b[a-zA-Z0-9_\+#\.-]+\b", text.lower())
    stopwords = {
        "what", "when", "where", "which", "who", "whom", "this", "that", "these", "those",
        "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
        "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
        "about", "against", "between", "into", "through", "during", "before", "after",
        "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
        "under", "again", "further", "then", "once", "can", "you", "explain", "describe",
        "tell", "how", "difference", "between", "work", "specifically", "would"
    }

    for w in clean_words:
        if len(w) > 2 and w not in stopwords and w not in extracted:
            extracted.append(w)

    # Return unique keywords preserving order
    return list(dict.fromkeys(extracted))


def normalize_context_skills(topic_or_skills: Union[str, List[str]], resume_profile: Optional[Dict[str, Any]] = None) -> List[str]:
    """
    Consolidate reference skills and concepts from the topic or resume profile.
    """
    target_skills = []

    # If resume profile provided, use all extracted skills
    if resume_profile and isinstance(resume_profile, dict):
        resume_skills = resume_profile.get("skills", [])
        target_skills.extend([s.lower() for s in resume_skills])
        if resume_profile.get("primary_domain"):
            target_skills.append(resume_profile["primary_domain"].lower())

    # If topic_or_skills is list
    if isinstance(topic_or_skills, list):
        target_skills.extend([str(s).lower() for s in topic_or_skills])
    elif isinstance(topic_or_skills, str) and topic_or_skills:
        topic_lower = topic_or_skills.lower().strip()
        target_skills.append(topic_lower)
        # Add mapped domain concepts
        for domain_key, concepts in DOMAIN_CONCEPT_MAP.items():
            if domain_key in topic_lower or topic_lower in domain_key:
                target_skills.extend(concepts)

    # General fallback concepts if empty
    if not target_skills:
        target_skills = DOMAIN_CONCEPT_MAP["general"]

    return list(dict.fromkeys(target_skills))


def generate_xai_explanation(
    question_text: str,
    matched_keywords: List[str],
    relevance_score: int,
    confidence: str,
    target_domain: str
) -> str:
    """
    Generates human-readable, transparent Explainable AI (XAI) rationale.
    """
    if relevance_score >= 80:
        matched_str = ", ".join(f"'{k}'" for k in matched_keywords[:4]) if matched_keywords else "core domain principles"
        return (
            f"High alignment ({relevance_score}%). This question directly assesses key competencies in "
            f"{target_domain} by evaluating concepts: {matched_str}."
        )
    elif relevance_score >= 60:
        matched_str = ", ".join(f"'{k}'" for k in matched_keywords[:3]) if matched_keywords else "technical foundations"
        return (
            f"Moderate alignment ({relevance_score}%). This question tests relevant architectural fundamentals "
            f"including {matched_str} related to {target_domain}."
        )
    else:
        return (
            f"Low alignment ({relevance_score}%). The question does not sufficiently correlate with the "
            f"target skills ({target_domain}). Question should be regenerated."
        )


def validate_question(
    question_text: str,
    topic_or_skills: Union[str, List[str]],
    resume_profile: Optional[Dict[str, Any]] = None,
    expected_keywords: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Main XAI Question Validation function.
    
    1. Extracts keywords from the question using spaCy.
    2. Compares against resume skills or selected topic domain.
    3. Computes question relevance score (0-100).
    4. Determines confidence level ('High', 'Medium', 'Low').
    5. Generates human-readable XAI explanation.
    
    Returns structured validation dictionary.
    """
    if not question_text or not question_text.strip():
        return {
            "relevance_score": 0,
            "is_valid": False,
            "confidence": "Low",
            "matched_keywords": [],
            "missing_skills": [],
            "explanation": "Empty or invalid question text provided.",
            "extracted_question_keywords": []
        }

    # 1. Extract keywords from question text with spaCy
    question_keywords = extract_keywords_with_spacy(question_text)

    # 2. Get normalized reference skills & concepts
    reference_skills = normalize_context_skills(topic_or_skills, resume_profile)

    # Add expected keywords from question metadata if available
    if expected_keywords:
        for ek in expected_keywords:
            reference_skills.append(ek.lower())
    reference_skills = list(dict.fromkeys(reference_skills))

    # 3. Match question keywords against reference skills
    matched_keywords = []
    q_text_lower = " " + question_text.lower() + " "

    for ref in reference_skills:
        ref_clean = ref.lower().strip()
        # Direct word boundary or substring match
        pattern = r"(?<!\w)" + re.escape(ref_clean) + r"(?!\w)"
        if re.search(pattern, q_text_lower) or any(ref_clean in kw or kw in ref_clean for kw in question_keywords):
            # Format display keyword
            display_kw = ref.title() if len(ref) > 3 and ref != "sql" else ref.upper()
            if ref == "sql":
                display_kw = "SQL"
            elif ref in ["gil", "oop", "api", "rest api"]:
                display_kw = ref.upper()
            elif ref in ["javascript", "typescript", "fastapi", "postgresql", "mongodb", "react"]:
                display_kw = ref.title()
                if ref == "javascript": display_kw = "JavaScript"
                elif ref == "typescript": display_kw = "TypeScript"
                elif ref == "fastapi": display_kw = "FastAPI"
                elif ref == "postgresql": display_kw = "PostgreSQL"
                elif ref == "mongodb": display_kw = "MongoDB"
            matched_keywords.append(display_kw)

    matched_keywords = list(dict.fromkeys(matched_keywords))

    # Determine missing priority skills from resume (top skills not covered in this single question)
    missing_skills = []
    if resume_profile and "skills" in resume_profile:
        for sk in resume_profile["skills"][:6]:
            if sk not in matched_keywords and sk.lower() not in [m.lower() for m in matched_keywords]:
                missing_skills.append(sk)

    # 4. Calculate Relevance Score (0 - 100)
    # Check for intro/general behavioral questions
    is_intro_or_general = any(w in q_text_lower for w in ["introduce yourself", "background", "achievements", "career", "project", "challenge", "collaborat"])
    
    if len(matched_keywords) >= 3:
        relevance_score = min(100, 85 + (len(matched_keywords) * 3))
    elif len(matched_keywords) == 2:
        relevance_score = 80
    elif len(matched_keywords) == 1:
        relevance_score = 70
    elif is_intro_or_general:
        relevance_score = 75
        matched_keywords.append("Technical Background")
    else:
        # Off-topic / generic with no domain match
        relevance_score = 45

    # 5. Determine Confidence Level
    if relevance_score >= 80:
        confidence = "High"
    elif relevance_score >= 60:
        confidence = "Medium"
    else:
        confidence = "Low"

    is_valid = (relevance_score >= 60)

    # 6. Generate XAI Explanation
    domain_label = str(topic_or_skills) if isinstance(topic_or_skills, str) else "Candidate Tech Stack"
    if resume_profile and resume_profile.get("primary_domain"):
        domain_label = resume_profile["primary_domain"]

    explanation = generate_xai_explanation(
        question_text=question_text,
        matched_keywords=matched_keywords,
        relevance_score=relevance_score,
        confidence=confidence,
        target_domain=domain_label
    )

    return {
        "relevance_score": relevance_score,
        "is_valid": is_valid,
        "confidence": confidence,
        "matched_keywords": matched_keywords,
        "missing_skills": missing_skills[:4],
        "explanation": explanation,
        "extracted_question_keywords": question_keywords[:6]
    }
