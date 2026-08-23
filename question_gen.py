"""
Question Generator module.
Generates interview questions based on topics or extracted resume skills.
Integrates with Explainable AI (XAI) validator (regenerating if score < 60%)
and Ollama LLM with curated fallback question banks.
"""

import json
import random
import requests
from typing import List, Dict, Any, Optional

from .question_validator import validate_question

OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

# Rich fallback question bank organized by domain/topic
QUESTION_BANKS: Dict[str, List[Dict[str, Any]]] = {
    "python": [
        {
            "id": "py_1",
            "question": "Can you explain the difference between mutable and immutable types in Python, and how they affect function arguments?",
            "expected_keywords": ["list", "tuple", "dict", "pass by assignment", "reference", "mutation", "id"],
            "category": "Core Python",
            "difficulty": "Medium"
        },
        {
            "id": "py_2",
            "question": "How does Python's memory management and garbage collection work, specifically regarding reference counting and cyclic references?",
            "expected_keywords": ["reference counting", "garbage collector", "cyclic references", "gc module", "generation", "deallocation"],
            "category": "Core Python",
            "difficulty": "Hard"
        },
        {
            "id": "py_3",
            "question": "What are Python decorators, and how would you implement a custom decorator to measure function execution time?",
            "expected_keywords": ["wrapper", "functools.wraps", "callable", "arguments", "closure", "time.time"],
            "category": "Advanced Python",
            "difficulty": "Medium"
        },
        {
            "id": "py_4",
            "question": "Explain the Global Interpreter Lock (GIL). What are its implications for multithreading vs multiprocessing in Python?",
            "expected_keywords": ["gil", "cpython", "concurrency", "cpu bound", "io bound", "multiprocessing", "threading"],
            "category": "Concurrency",
            "difficulty": "Hard"
        },
        {
            "id": "py_5",
            "question": "How do generators and the 'yield' keyword differ from standard list comprehensions in terms of memory efficiency?",
            "expected_keywords": ["yield", "lazy evaluation", "iterator", "memory footprint", "next()", "stream"],
            "category": "Core Python",
            "difficulty": "Medium"
        },
        {
            "id": "py_6",
            "question": "Describe the difference between `@classmethod`, `@staticmethod`, and regular instance methods in Python.",
            "expected_keywords": ["cls", "self", "factory method", "instance", "class namespace", "binding"],
            "category": "OOP",
            "difficulty": "Easy"
        },
        {
            "id": "py_7",
            "question": "How do you handle exceptions effectively in Python? What is the purpose of the 'finally' and 'else' blocks in try-except?",
            "expected_keywords": ["try", "except", "finally", "cleanup", "custom exception", "raise"],
            "category": "Error Handling",
            "difficulty": "Easy"
        }
    ],
    "sql": [
        {
            "id": "sql_1",
            "question": "What is the difference between WHERE and HAVING clauses in SQL, and when must you use HAVING?",
            "expected_keywords": ["group by", "aggregate functions", "filtering", "pre-aggregation", "post-aggregation", "count", "sum"],
            "category": "Queries",
            "difficulty": "Easy"
        },
        {
            "id": "sql_2",
            "question": "Can you explain the differences between INNER JOIN, LEFT JOIN, RIGHT JOIN, and FULL OUTER JOIN with examples?",
            "expected_keywords": ["null values", "matching rows", "all rows left", "cartesian", "relationship", "on clause"],
            "category": "Joins",
            "difficulty": "Easy"
        },
        {
            "id": "sql_3",
            "question": "What are database indexes? How do B-Trees work, and what are the trade-offs between read speed and write performance?",
            "expected_keywords": ["index", "b-tree", "lookup", "binary search", "write overhead", "insert", "update", "scan"],
            "category": "Performance",
            "difficulty": "Hard"
        },
        {
            "id": "sql_4",
            "question": "What are Window Functions in SQL (like ROW_NUMBER, RANK, DENSE_RANK), and how do they differ from GROUP BY?",
            "expected_keywords": ["over", "partition by", "order by", "ranking", "retaining rows", "running total"],
            "category": "Advanced SQL",
            "difficulty": "Medium"
        },
        {
            "id": "sql_5",
            "question": "Explain ACID properties in relational databases and how transactions guarantee data integrity.",
            "expected_keywords": ["atomicity", "consistency", "isolation", "durability", "transaction", "rollback", "commit"],
            "category": "Database Internals",
            "difficulty": "Medium"
        },
        {
            "id": "sql_6",
            "question": "What is Database Normalization (1NF, 2NF, 3NF, BCNF), and when might you intentionally denormalize a database?",
            "expected_keywords": ["redundancy", "anomaly", "foreign key", "performance", "read-heavy", "reporting"],
            "category": "Schema Design",
            "difficulty": "Medium"
        }
    ],
    "javascript": [
        {
            "id": "js_1",
            "question": "Explain the JavaScript Event Loop, Call Stack, Microtask queue (Promises), and Macrotask queue (setTimeout).",
            "expected_keywords": ["event loop", "call stack", "microtask", "macrotask", "promises", "settimeout", "async"],
            "category": "Asynchronous JS",
            "difficulty": "Hard"
        },
        {
            "id": "js_2",
            "question": "What are Closures in JavaScript, and what are practical use cases for them?",
            "expected_keywords": ["lexical scope", "outer function", "state preservation", "private variables", "currying", "encapsulation"],
            "category": "Core JS",
            "difficulty": "Medium"
        },
        {
            "id": "js_3",
            "question": "What is the difference between `var`, `let`, and `const`, especially regarding hoisting, block scope, and temporal dead zone?",
            "expected_keywords": ["block scope", "function scope", "hoisting", "temporal dead zone", "reassignment", "mutation"],
            "category": "ES6+",
            "difficulty": "Easy"
        },
        {
            "id": "js_4",
            "question": "Explain how prototypal inheritance works in JavaScript and how ES6 classes relate to prototypes under the hood.",
            "expected_keywords": ["prototype chain", "__proto__", "constructor", "syntactic sugar", "object.create", "inheritance"],
            "category": "OOP in JS",
            "difficulty": "Medium"
        },
        {
            "id": "js_5",
            "question": "How do Promises work in JavaScript, and how does async/await make asynchronous code cleaner to read and handle errors?",
            "expected_keywords": ["pending", "fulfilled", "rejected", "try catch", "async await", "promise.all", "chaining"],
            "category": "Asynchronous JS",
            "difficulty": "Easy"
        },
        {
            "id": "js_6",
            "question": "What is the difference between debounce and throttle? When would you use each one on a web page?",
            "expected_keywords": ["debounce", "throttle", "rate limiting", "search input", "scroll event", "resize event"],
            "category": "Frontend Performance",
            "difficulty": "Medium"
        }
    ],
    "react": [
        {
            "id": "react_1",
            "question": "How does React's Virtual DOM and Reconciliation algorithm work, and why are 'key' props essential in lists?",
            "expected_keywords": ["virtual dom", "diffing algorithm", "re-render", "keys", "fiber", "batching"],
            "category": "React Internals",
            "difficulty": "Medium"
        },
        {
            "id": "react_2",
            "question": "Explain the rules of React Hooks and the purpose of `useEffect`, `useMemo`, and `useCallback` with regard to performance.",
            "expected_keywords": ["dependency array", "memoization", "referential equality", "side effects", "cleanup function"],
            "category": "React Hooks",
            "difficulty": "Medium"
        },
        {
            "id": "react_3",
            "question": "How do you manage complex application state in React? Compare React Context API with dedicated state managers like Redux or Zustand.",
            "expected_keywords": ["global state", "prop drilling", "context api", "re-render overhead", "actions", "reducers"],
            "category": "State Management",
            "difficulty": "Hard"
        }
    ],
    "machine_learning": [
        {
            "id": "ml_1",
            "question": "What is the Bias-Variance Tradeoff in machine learning, and what techniques do you use to prevent overfitting?",
            "expected_keywords": ["overfitting", "underfitting", "regularization", "l1 l2", "cross validation", "dropout", "complexity"],
            "category": "Fundamentals",
            "difficulty": "Medium"
        },
        {
            "id": "ml_2",
            "question": "Explain how the Self-Attention mechanism works in Transformer architectures and why it improves upon RNNs.",
            "expected_keywords": ["query key value", "dot product", "attention matrix", "parallelization", "long range dependencies"],
            "category": "Deep Learning / NLP",
            "difficulty": "Hard"
        },
        {
            "id": "ml_3",
            "question": "How do you evaluate classification models when dealing with heavily imbalanced datasets?",
            "expected_keywords": ["precision", "recall", "f1-score", "roc auc", "confusion matrix", "smote", "class weights"],
            "category": "Model Evaluation",
            "difficulty": "Medium"
        }
    ],
    "general": [
        {
            "id": "gen_1",
            "question": "Can you introduce yourself, summarize your technical background, and describe what you are looking for in your next role?",
            "expected_keywords": ["experience", "projects", "skills", "collaboration", "goals", "impact"],
            "category": "Introduction",
            "difficulty": "Easy"
        },
        {
            "id": "gen_2",
            "question": "Tell me about a challenging technical bug or architectural problem you faced recently. How did you diagnose and resolve it?",
            "expected_keywords": ["root cause", "debugging", "troubleshooting", "testing", "monitoring", "solution", "lessons learned"],
            "category": "Problem Solving",
            "difficulty": "Medium"
        },
        {
            "id": "gen_3",
            "question": "How do you approach designing a scalable RESTful API or backend service from scratch?",
            "expected_keywords": ["endpoints", "status codes", "authentication", "rate limiting", "database design", "caching", "docs"],
            "category": "System Design",
            "difficulty": "Medium"
        },
        {
            "id": "gen_4",
            "question": "Describe a scenario where you disagreed with a colleague or manager regarding a technical decision. How did you reach a resolution?",
            "expected_keywords": ["communication", "trade-offs", "data driven", "compromise", "collaboration", "respect"],
            "category": "Behavioral",
            "difficulty": "Medium"
        }
    ]
}


def query_ollama_for_question(topic_or_skills: str, question_num: int, previous_questions: List[str]) -> Optional[Dict[str, Any]]:
    """Try to generate an interview question via local Ollama LLM."""
    try:
        prev_context = "\n".join([f"- {q}" for q in previous_questions[-3:]]) if previous_questions else "None"
        prompt = (
            f"You are an expert technical interviewer conducting a mock interview on '{topic_or_skills}'.\n"
            f"Generate question #{question_num}.\n"
            f"Avoid these recently asked questions:\n{prev_context}\n\n"
            f"Return ONLY a valid JSON object with the following schema, no markdown formatting or commentary:\n"
            f'{{"question": "Clear, concise technical interview question text", '
            f'"expected_keywords": ["keyword1", "keyword2", "keyword3"], '
            f'"category": "Technical Topic", "difficulty": "Medium"}}'
        )

        response = requests.post(
            OLLAMA_API_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json"
            },
            timeout=4.0
        )
        if response.status_code == 200:
            result = response.json()
            raw_text = result.get("response", "")
            data = json.loads(raw_text)
            if "question" in data:
                return {
                    "id": f"ollama_{question_num}_{random.randint(100, 999)}",
                    "question": data["question"],
                    "expected_keywords": data.get("expected_keywords", [topic_or_skills]),
                    "category": data.get("category", topic_or_skills.title()),
                    "difficulty": data.get("difficulty", "Medium")
                }
    except Exception:
        pass
    return None


def normalize_topic_key(topic: str) -> str:
    """Normalize topic string to matching bank key."""
    t = topic.lower().strip()
    if "python" in t:
        return "python"
    elif "sql" in t or "database" in t or "postgres" in t:
        return "sql"
    elif "javascript" in t or "js" in t or "typescript" in t or "node" in t:
        return "javascript"
    elif "react" in t or "frontend" in t:
        return "react"
    elif "machine learning" in t or "data science" in t or "ai" in t:
        return "machine_learning"
    return "general"


def apply_validation_to_question(
    q: Dict[str, Any],
    topic_or_skills: Any,
    resume_profile: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Validates a question using XAI validator and embeds validation attributes.
    """
    q_copy = dict(q)
    val = validate_question(
        question_text=q_copy["question"],
        topic_or_skills=topic_or_skills,
        resume_profile=resume_profile,
        expected_keywords=q_copy.get("expected_keywords", [])
    )
    q_copy["validation"] = val
    q_copy["validation_score"] = val["relevance_score"]
    q_copy["validation_explanation"] = val["explanation"]
    q_copy["matched_keywords"] = val["matched_keywords"]
    q_copy["confidence"] = val["confidence"]
    q_copy["is_valid"] = val["is_valid"]
    return q_copy


def generate_questions_for_topic(topic: str, count: int = 5) -> List[Dict[str, Any]]:
    """
    Generate an ordered list of validated questions for a chosen topic.
    Discards & regenerates any question with relevance score < 60%.
    """
    bank_key = normalize_topic_key(topic)
    topic_questions = QUESTION_BANKS.get(bank_key, QUESTION_BANKS["general"]).copy()
    random.shuffle(topic_questions)

    # Add introduction question at index 0
    intro_q = QUESTION_BANKS["general"][0]
    candidate_pool = [intro_q] + [q for q in topic_questions if q["id"] != intro_q["id"]]

    # Also include general pool for overflow
    for gen_q in QUESTION_BANKS["general"]:
        if gen_q not in candidate_pool:
            candidate_pool.append(gen_q)

    validated_questions: List[Dict[str, Any]] = []

    for raw_q in candidate_pool:
        # Validate question
        validated_q = apply_validation_to_question(raw_q, topic_or_skills=topic)

        # Enforce XAI validation threshold (>= 60%)
        if validated_q["is_valid"] and validated_q not in validated_questions:
            validated_questions.append(validated_q)

        if len(validated_questions) >= count:
            break

    # If count not met, pad with validated intro questions
    if len(validated_questions) < count:
        for raw_q in QUESTION_BANKS["general"]:
            validated_q = apply_validation_to_question(raw_q, topic_or_skills=topic)
            if validated_q["is_valid"] and validated_q not in validated_questions:
                validated_questions.append(validated_q)
            if len(validated_questions) >= count:
                break

    return validated_questions[:count]


def generate_questions_for_resume(resume_profile: Dict[str, Any], count: int = 5) -> List[Dict[str, Any]]:
    """
    Generate questions dynamically mapped to candidate skills in resume,
    validated with XAI layer.
    """
    skills = resume_profile.get("skills", [])
    name = resume_profile.get("name", "Candidate")
    domain = resume_profile.get("primary_domain", "Software Engineering")
    
    candidate_pool: List[Dict[str, Any]] = []

    # 1. Introduction question customized with candidate name
    candidate_pool.append({
        "id": "resume_intro",
        "question": f"Welcome {name}! To start, could you please give us a brief introduction of yourself and highlight key achievements from your career?",
        "expected_keywords": ["experience", "projects", "role", "background", "achievements"],
        "category": "Introduction",
        "difficulty": "Easy"
    })

    # Match questions from bank based on detected skills
    matched_skills = [s.lower() for s in skills]
    candidate_banks = []

    if any(s in matched_skills for s in ["python", "django", "flask", "fastapi"]):
        candidate_banks.append("python")
    if any(s in matched_skills for s in ["sql", "postgresql", "mysql", "mongodb"]):
        candidate_banks.append("sql")
    if any(s in matched_skills for s in ["javascript", "typescript", "node.js", "express"]):
        candidate_banks.append("javascript")
    if any(s in matched_skills for s in ["react", "vue", "vue.js", "angular", "next.js"]):
        candidate_banks.append("react")
    if any(s in matched_skills for s in ["machine learning", "deep learning", "nlp", "tensorflow", "pytorch"]):
        candidate_banks.append("machine_learning")

    if not candidate_banks:
        candidate_banks = ["python", "sql", "general"]

    for b in candidate_banks:
        bank_qs = QUESTION_BANKS.get(b, []).copy()
        random.shuffle(bank_qs)
        for q in bank_qs:
            if q not in candidate_pool:
                candidate_pool.append(q)

    # Add targeted deep dive for candidate top skills
    if skills:
        top_skill = skills[0]
        candidate_pool.append({
            "id": f"skill_custom_{top_skill.lower()}",
            "question": f"Your resume highlights proficiency in {top_skill}. Could you share an architectural or real-world challenge you solved using {top_skill}?",
            "expected_keywords": [top_skill.lower(), "architecture", "challenge", "optimization", "result"],
            "category": f"{top_skill} Deep Dive",
            "difficulty": "Medium"
        })

    # Validate each question against candidate profile
    validated_questions: List[Dict[str, Any]] = []

    for raw_q in candidate_pool:
        validated_q = apply_validation_to_question(raw_q, topic_or_skills=skills, resume_profile=resume_profile)
        if validated_q["is_valid"] and validated_q not in validated_questions:
            validated_questions.append(validated_q)
        if len(validated_questions) >= count:
            break

    # If count not met, fill with general validated questions
    if len(validated_questions) < count:
        for gen_q in QUESTION_BANKS["general"]:
            validated_q = apply_validation_to_question(gen_q, topic_or_skills=skills, resume_profile=resume_profile)
            if validated_q["is_valid"] and validated_q not in validated_questions:
                validated_questions.append(validated_q)
            if len(validated_questions) >= count:
                break

    return validated_questions[:count]


def get_next_question(
    topic_or_skills: Any,
    question_index: int,
    previous_questions: List[str],
    resume_profile: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Fetch an individual question dynamically (used for endless interviews)
    ensuring it passes XAI validation (score >= 60%).
    """
    context_str = topic_or_skills if isinstance(topic_or_skills, str) else "Software Engineering"
    
    # Try Ollama LLM with validation
    ollama_q = query_ollama_for_question(context_str, question_index + 1, previous_questions)
    if ollama_q:
        validated_ollama = apply_validation_to_question(ollama_q, topic_or_skills, resume_profile)
        if validated_ollama["is_valid"]:
            return validated_ollama

    # Fallback to bank search
    bank_key = normalize_topic_key(context_str)
    bank = QUESTION_BANKS.get(bank_key, QUESTION_BANKS["general"]).copy()
    random.shuffle(bank)

    for q in bank:
        if q["question"] not in previous_questions:
            validated_q = apply_validation_to_question(q, topic_or_skills, resume_profile)
            if validated_q["is_valid"]:
                return validated_q

    # Check general bank
    gen_bank = QUESTION_BANKS["general"].copy()
    random.shuffle(gen_bank)
    for q in gen_bank:
        if q["question"] not in previous_questions:
            validated_q = apply_validation_to_question(q, topic_or_skills, resume_profile)
            if validated_q["is_valid"]:
                return validated_q

    # Ultimate fallback validated
    fallback_q = bank[question_index % len(bank)]
    return apply_validation_to_question(fallback_q, topic_or_skills, resume_profile)
