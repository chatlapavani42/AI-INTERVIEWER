"""
Speech Analyzer module.
Transcribes audio using OpenAI Whisper (or fallback audio recognizers),
calculates speaking speed (WPM), counts filler words, and assesses speech cadence.
"""

import os
import re
import wave
import subprocess
from typing import Dict, Any, List

# List of filler words and phrase patterns
FILLER_PATTERNS = [
    r"\bum+\b",
    r"\buh+\b",
    r"\bah+\b",
    r"\ber+\b",
    r"\blike\b",
    r"\byou know\b",
    r"\bbasically\b",
    r"\bactually\b",
    r"\bsort of\b",
    r"\bkind of\b",
    r"\bi mean\b",
    r"\bright\b",
    r"\bhmm+\b"
]

# Lazy-loaded Whisper model reference
_whisper_model = None


def get_whisper_model():
    """Load Whisper model lazily to conserve startup resources."""
    global _whisper_model
    if _whisper_model is None:
        try:
            import whisper
            print("Loading OpenAI Whisper 'base' model...")
            _whisper_model = whisper.load_model("base")
        except ImportError:
            print("OpenAI Whisper library not installed; will attempt alternative speech transcription.")
            _whisper_model = False
        except Exception as e:
            print(f"Error loading Whisper model: {e}")
            _whisper_model = False
    return _whisper_model


def get_audio_duration_seconds(audio_path: str) -> float:
    """Determine audio duration in seconds."""
    if not os.path.exists(audio_path):
        return 0.0

    # Try wave module if WAV
    if audio_path.lower().endswith(".wav"):
        try:
            with wave.open(audio_path, "r") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                if rate > 0:
                    return max(1.0, frames / float(rate))
        except Exception:
            pass

    # Try ffprobe / ffmpeg if available on system
    try:
        cmd = [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", audio_path
        ]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3)
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
    except Exception:
        pass

    # Fallback estimate based on file size (assuming ~16-32 KB/s for compressed audio)
    try:
        size = os.path.getsize(audio_path)
        return max(5.0, min(120.0, size / 24000.0))
    except Exception:
        return 30.0


def transcribe_audio_file(audio_path: str) -> str:
    """Transcribe audio to text via Whisper or available speech engines."""
    if not os.path.exists(audio_path) or os.path.getsize(audio_path) == 0:
        return ""

    # 1. Try OpenAI Whisper
    model = get_whisper_model()
    if model:
        try:
            result = model.transcribe(audio_path, fp16=False)
            return result.get("text", "").strip()
        except Exception as e:
            print(f"Whisper transcription failed: {e}")

    # 2. Try SpeechRecognition library if installed
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.AudioFile(audio_path) as source:
            audio_data = r.record(source)
            text = r.recognize_google(audio_data)
            if text:
                return text.strip()
    except Exception:
        pass

    return ""


def count_filler_words(text: str) -> Dict[str, Any]:
    """Count filler words and occurrences in transcript."""
    if not text:
        return {"total_fillers": 0, "breakdown": {}, "filler_percentage": 0.0}

    text_lower = text.lower()
    words = re.findall(r"\b[a-z']+\b", text_lower)
    total_words = len(words)
    breakdown = {}
    total_fillers = 0

    for pattern in FILLER_PATTERNS:
        matches = re.findall(pattern, text_lower)
        clean_name = pattern.replace(r"\b", "").replace("+", "")
        if matches:
            count = len(matches)
            breakdown[clean_name] = count
            total_fillers += count

    filler_percentage = round((total_fillers / max(1, total_words)) * 100, 1)

    return {
        "total_fillers": total_fillers,
        "breakdown": breakdown,
        "filler_percentage": filler_percentage
    }


def analyze_speech(audio_path: str, transcript_override: str = None) -> Dict[str, Any]:
    """
    Main speech analysis function.
    Calculates transcription, WPM speaking speed, filler words, and fluency metrics.
    """
    duration = get_audio_duration_seconds(audio_path) if audio_path else 30.0

    # Get transcript
    if transcript_override:
        transcript = transcript_override
    elif audio_path and os.path.exists(audio_path):
        transcript = transcribe_audio_file(audio_path)
    else:
        transcript = ""

    # Tokenize words
    words = re.findall(r"\b[a-zA-Z']+\b", transcript)
    word_count = len(words)

    # Calculate Speaking Speed (Words Per Minute)
    effective_duration_mins = max(0.1, duration / 60.0)
    wpm = round(word_count / effective_duration_mins, 1)

    # Evaluate WPM Cadence
    # Ideal professional speaking pace is roughly 120 - 160 WPM
    if wpm == 0:
        pace_evaluation = "No speech detected"
        pace_score = 30
    elif 120 <= wpm <= 160:
        pace_evaluation = "Optimal speaking pace"
        pace_score = 95
    elif 100 <= wpm < 120 or 160 < wpm <= 180:
        pace_evaluation = "Good speaking pace"
        pace_score = 80
    elif 70 <= wpm < 100:
        pace_evaluation = "Slightly slow pace"
        pace_score = 65
    elif 180 < wpm <= 220:
        pace_evaluation = "Slightly fast pace"
        pace_score = 65
    elif wpm < 70:
        pace_evaluation = "Too slow / hesitant"
        pace_score = 50
    else:
        pace_evaluation = "Too fast / rushed"
        pace_score = 50

    # Filler words analysis
    filler_data = count_filler_words(transcript)
    fillers_count = filler_data["total_fillers"]
    filler_ratio = filler_data["filler_percentage"]

    # Filler score penalty (0 - 100)
    # < 2% fillers = ~95 score; > 10% fillers = ~40 score
    if word_count == 0:
        fluency_score = 30
    else:
        filler_penalty = min(50, filler_ratio * 4)
        fluency_score = max(20, min(100, int(pace_score - filler_penalty)))

    return {
        "transcript": transcript,
        "duration_seconds": round(duration, 1),
        "word_count": word_count,
        "wpm": wpm,
        "pace_evaluation": pace_evaluation,
        "filler_words_count": fillers_count,
        "filler_breakdown": filler_data["breakdown"],
        "filler_percentage": filler_ratio,
        "fluency_score": fluency_score
    }
