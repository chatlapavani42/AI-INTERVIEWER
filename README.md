# AI Interviewer 🎙️👁️🧠

A complete, full-stack **AI-powered Mock Interview Web Application** featuring multimodal analysis (Audio/Speech via Whisper, Computer Vision Eye Tracking via OpenCV/MediaPipe, Semantic Relevance Scoring via Sentence Transformers, and SQLite Session Persistence).

---

## 🌟 Key Features

### 1. 📄 Resume-Driven & Topic Practice Modes
- **Resume Interview**: Upload any **PDF** or **TXT** resume (or pick from 3 preloaded developer profiles). Our NLP parser extracts:
  - Technical skills taxonomy (Languages, Frameworks, Databases, Cloud/DevOps, AI/Data)
  - Approximate experience years & domain classification
  - Candidate profile summary
  - Automatically generates role-specific interview questions tailored to the candidate's actual tech stack.
- **Topic Practice**: Select from curated domains including **Python Core & Backend**, **SQL & Database Internals**, **JavaScript & Web Architecture**, **React & Modern UI**, **Machine Learning / NLP**, or enter any **Custom Topic**.

### 2. 🎥 Live Multimodal Interview Chamber
- **Webcam & Mic Feed**: Real-time mirrored webcam viewfinder with centering guide.
- **Live Audio VU Meter**: Real-time decibel waveform audio visualizer using Web Audio API.
- **2-Minute Timer**: Built-in countdown timer per question with visual warning thresholds.
- **Unlimited Questions**: Click "Next Question" to proceed continuously or "End & Generate Report" when done.
- **Ollama Integration**: Seamless hook to generate dynamic questions via local LLMs (`llama3.2`), with built-in question banks as fallback.

### 3. 🧠 Multimodal AI Analysis Engine
- **Speech & Cadence Analysis**:
  - Transcribes audio using **OpenAI Whisper**.
  - Counts and categorizes **Filler Words** (*um*, *uh*, *like*, *you know*, *basically*, *actually*).
  - Measures **Words Per Minute (WPM)** speaking speed against optimal professional standards (120-160 WPM).
- **Computer Vision Eye Tracking**:
  - Gaze and face presence detection using **OpenCV Haar Cascades** and **MediaPipe Face Mesh**.
  - Measures camera eye contact percentage across sampled video frames.
- **Semantic Content Relevance**:
  - Evaluates question-answer alignment and technical depth using **Sentence Transformers** (with TF-IDF cosine fallback).
  - Keyword and key concept coverage detection.
- **Multi-Dimensional Scoring**:
  - **Relevance Score (0-100)**
  - **Fluency Score (0-100)**
  - **Communication Score (0-100)**
  - **Engagement Score (0-100)**
  - **Overall Composite Score (0-100)**

### 4. 📊 Comprehensive Results Dashboard & History
- Visual score ring donut and tier badges (e.g., *Exceptional Mastery*, *Strong Candidate*).
- Category progress meters and speaking statistics.
- Dynamic **Strengths** and **Areas for Improvement** recommendations.
- Question-by-question deep dive with full transcripts, keyword matches, and AI feedback.
- One-click **Print / Download PDF Report**.
- **Past Interview History** log with overall scores and direct report review links.

---

## 🏗️ Project Structure

```
ai-interviewer/
├── app.py                     # Flask web server, API routes, and SQLite management
├── requirements.txt           # Python dependency specifications
├── database.db                # SQLite database (auto-generated on launch)
├── static/
│   ├── css/
│   │   └── style.css          # Modern dark-mode UI with glassmorphism & gradients
│   └── js/
│       ├── main.js            # Global scripts
│       ├── recording.js       # Camera, Audio VU meter, MediaRecorder & Timer
│       └── dashboard.js       # Score ring animation and report export
├── templates/
│   ├── base.html              # Base layout with navigation & footer
│   ├── index.html             # Landing page with mode selection & feature highlights
│   ├── resume.html            # Resume upload & skill extraction preview
│   ├── topic.html             # Topic selection grid & custom topic input
│   ├── interview.html         # Live webcam/mic interview chamber
│   ├── dashboard.html         # Multimodal results dashboard & feedback
│   └── history.html           # Historical interview sessions table
├── models/
│   ├── __init__.py
│   ├── resume_parser.py       # PDF/TXT extraction, skill taxonomies, experience years
│   ├── question_gen.py        # Curated question banks, resume matching, Ollama LLM
│   ├── speech_analyzer.py     # Whisper transcription, WPM speed, filler words
│   ├── content_analyzer.py    # Semantic similarity & keyword coverage
│   ├── video_analyzer.py      # OpenCV / MediaPipe eye gaze & facial centering
│   └── scoring.py             # Multidimensional scoring engine & suggestions
├── sample_data/
│   ├── resumes/
│   │   ├── resume_python_dev.txt
│   │   ├── resume_frontend_dev.txt
│   │   └── resume_data_engineer.txt
│   └── sample_questions.json
└── uploads/                   # Media recordings and uploaded resumes
```

---

## 🚀 Getting Started

### 1. Install Dependencies
```bash
cd ai-interviewer
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```

### 3. Open in Browser
Navigate to **`http://127.0.0.1:5000`** in your browser.

---

## 🧪 Testing with Sample Resumes
On the **Resume Interview** page (`/resume`), you can click any of the 3 quick-test buttons:
1. **Python Backend**: Alex Rivera (5+ yrs, FastAPI, PostgreSQL, Redis, Docker, AWS)
2. **Frontend React**: Elena Chen (4+ yrs, TypeScript, React, Next.js, Redux, GraphQL)
3. **Data Engineer**: Marcus Thorne (3+ yrs, Python, SQL, Spark, Airflow, Snowflake)

Or upload your own custom resume PDF/TXT!
