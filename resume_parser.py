"""
Resume parser module for extracting text, skills, experience, and domain tags from PDF and TXT resumes.
"""

import os
import re
from typing import Dict, List, Any

# Canonical casing dictionary
CANONICAL_SKILL_NAMES = {
    "python": "Python",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
    "c": "C",
    "ruby": "Ruby",
    "php": "PHP",
    "golang": "Golang",
    "go": "Go",
    "rust": "Rust",
    "swift": "Swift",
    "kotlin": "Kotlin",
    "scala": "Scala",
    "r": "R",
    "dart": "Dart",
    "html": "HTML5",
    "css": "CSS3",
    "sql": "SQL",
    "react": "React",
    "angular": "Angular",
    "vue": "Vue.js",
    "vue.js": "Vue.js",
    "next.js": "Next.js",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "express": "Express",
    "django": "Django",
    "flask": "Flask",
    "fastapi": "FastAPI",
    "spring": "Spring Boot",
    "spring boot": "Spring Boot",
    "asp.net": "ASP.NET",
    "laravel": "Laravel",
    "ruby on rails": "Ruby on Rails",
    "flutter": "Flutter",
    "react native": "React Native",
    "tailwind": "Tailwind CSS",
    "bootstrap": "Bootstrap",
    "postgresql": "PostgreSQL",
    "postgres": "PostgreSQL",
    "mysql": "MySQL",
    "sqlite": "SQLite",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "elasticsearch": "Elasticsearch",
    "cassandra": "Cassandra",
    "dynamodb": "DynamoDB",
    "oracle": "Oracle",
    "mariadb": "MariaDB",
    "firebase": "Firebase",
    "supabase": "Supabase",
    "aws": "AWS",
    "azure": "Azure",
    "gcp": "GCP",
    "google cloud": "GCP",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
    "jenkins": "Jenkins",
    "github actions": "GitHub Actions",
    "gitlab": "GitLab",
    "ansible": "Ansible",
    "nginx": "Nginx",
    "linux": "Linux",
    "machine learning": "Machine Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "computer vision": "Computer Vision",
    "tensorflow": "TensorFlow",
    "pytorch": "PyTorch",
    "keras": "Keras",
    "scikit-learn": "Scikit-Learn",
    "sklearn": "Scikit-Learn",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "opencv": "OpenCV",
    "llm": "LLMs",
    "transformers": "Transformers",
    "langchain": "LangChain",
    "whisper": "Whisper",
    "hugging face": "Hugging Face",
    "data science": "Data Science",
    "data analysis": "Data Analysis",
    "spark": "Apache Spark",
    "rest api": "REST APIs",
    "graphql": "GraphQL",
    "microservices": "Microservices",
    "system design": "System Design",
    "agile": "Agile",
    "scrum": "Scrum",
    "oop": "OOP",
    "git": "Git"
}

SKILL_PATTERNS = {
    "languages": [
        "python", "javascript", "typescript", "java", "c\\+\\+", "c#", "c", "ruby", "php",
        "golang", "go", "rust", "swift", "kotlin", "scala", "r", "dart", "html", "css", "sql"
    ],
    "frameworks": [
        "react", "angular", "vue", "vue.js", "next.js", "node.js", "nodejs", "express",
        "django", "flask", "fastapi", "spring", "spring boot", "asp.net", "laravel",
        "ruby on rails", "flutter", "react native", "tailwind", "bootstrap"
    ],
    "databases": [
        "postgresql", "postgres", "mysql", "sqlite", "mongodb", "redis", "elasticsearch",
        "cassandra", "dynamodb", "oracle", "mariadb", "firebase", "supabase"
    ],
    "cloud_devops": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "k8s", "terraform",
        "ci/cd", "jenkins", "github actions", "gitlab", "ansible", "nginx", "linux"
    ],
    "ai_data": [
        "machine learning", "deep learning", "nlp", "computer vision", "tensorflow", "pytorch",
        "keras", "scikit-learn", "sklearn", "pandas", "numpy", "opencv", "llm", "transformers",
        "langchain", "whisper", "hugging face", "data science", "data analysis", "spark"
    ],
    "concepts": [
        "rest api", "graphql", "microservices", "system design", "agile", "scrum",
        "oop", "git"
    ]
}


def extract_text_from_txt(file_path: str) -> str:
    """Extract text from plain text resume."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        print(f"Error reading TXT file {file_path}: {e}")
        return ""


def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from PDF using pypdf, PyPDF2, or raw stream parsing."""
    text = ""
    # Try pypdf
    try:
        import pypdf
        reader = pypdf.PdfReader(file_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        if text.strip():
            return text
    except Exception:
        pass

    # Try PyPDF2
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(file_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        if text.strip():
            return text
    except Exception:
        pass

    return text or "Unable to extract text from PDF. Please ensure text is selectable."


def extract_email(text: str) -> str:
    """Extract candidate email address."""
    match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", text)
    return match.group(0) if match else ""


def extract_phone(text: str) -> str:
    """Extract candidate phone number."""
    match = re.search(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text)
    return match.group(0) if match else ""


def extract_name(text: str) -> str:
    """Extract candidate name from beginning of resume."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return "Candidate"
    
    first_line = lines[0]
    words = first_line.split()
    if 1 <= len(words) <= 4 and all(re.match(r"^[A-Za-z\.\'-]+$", w) for w in words):
        return first_line
    return lines[0][:40]


def extract_skills(text: str) -> Dict[str, List[str]]:
    """Extract skills grouped by category with canonical display names."""
    text_lower = " " + text.lower() + " "
    clean_text = re.sub(r"[,\(\)\[\]:;\n]", " ", text_lower)

    found_skills: Dict[str, List[str]] = {}

    for category, skill_list in SKILL_PATTERNS.items():
        matched_cat = []
        for raw_pattern in skill_list:
            clean_skill = raw_pattern.replace("\\", "")
            pattern = r"(?<!\w)" + re.escape(clean_skill) + r"(?!\w)"
            if re.search(pattern, clean_text):
                display_name = CANONICAL_SKILL_NAMES.get(clean_skill, clean_skill.title())
                matched_cat.append(display_name)
        if matched_cat:
            found_skills[category] = sorted(list(set(matched_cat)))

    return found_skills


def extract_experience_years(text: str) -> int:
    """Extract approximate years of experience from resume."""
    matches = re.findall(r"(\d+)\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:experience|exp)", text, re.IGNORECASE)
    if matches:
        try:
            return max(int(m) for m in matches)
        except Exception:
            pass
    return 1


def parse_resume(file_path: str) -> Dict[str, Any]:
    """
    Main function to parse resume and return structured profile.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Resume file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        raw_text = extract_text_from_pdf(file_path)
    else:
        raw_text = extract_text_from_txt(file_path)

    name = extract_name(raw_text)
    email = extract_email(raw_text)
    phone = extract_phone(raw_text)
    skills_by_category = extract_skills(raw_text)
    exp_years = extract_experience_years(raw_text)

    all_skills = []
    for cat_skills in skills_by_category.values():
        all_skills.extend(cat_skills)
    all_skills = sorted(list(set(all_skills)))

    primary_domain = "Software Engineering"
    if "ai_data" in skills_by_category and len(skills_by_category["ai_data"]) >= 2:
        primary_domain = "AI & Data Science"
    elif "frameworks" in skills_by_category and any(s in ["React", "Vue.js", "Next.js"] for s in skills_by_category["frameworks"]):
        primary_domain = "Frontend / Full-Stack Development"
    elif "languages" in skills_by_category and "Python" in skills_by_category["languages"]:
        primary_domain = "Python Backend Engineering"

    summary = (
        f"{name} is an experienced professional in {primary_domain} "
        f"with approximately {exp_years}+ years of experience. "
        f"Key competencies include {', '.join(all_skills[:6]) if all_skills else 'General Software Development'}."
    )

    return {
        "name": name,
        "email": email,
        "phone": phone,
        "experience_years": exp_years,
        "primary_domain": primary_domain,
        "skills": all_skills,
        "skills_by_category": skills_by_category,
        "summary": summary,
        "raw_text_length": len(raw_text),
        "raw_text_preview": raw_text[:500]
    }
