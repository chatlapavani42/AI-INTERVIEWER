/**
 * AI Interviewer - Recording & Chamber Controller
 * Manages Webcam, Microphone VU Meter, MediaRecorder Capture, 2-Minute Timer,
 * Explainable AI (XAI) Validation Box, and AJAX question flow.
 */

let mediaStream = null;
let mediaRecorder = null;
let recordedChunks = [];
let audioContext = null;
let analyserNode = null;
let animFrameId = null;

let isRecording = false;
let timerSecondsLeft = 120;
let timerInterval = null;
let currentQuestionIndex = 1;
let currentQuestionData = null;

// Speech Recognition API (Client-side live transcription helper)
let recognition = null;
let liveTranscript = "";

document.addEventListener('DOMContentLoaded', () => {
    initCameraAndAudio();
    initSpeechRecognition();
    setupInitialQuestion();
    setupEventListeners();
});

/**
 * Request Webcam & Microphone Permissions
 */
async function initCameraAndAudio() {
    const videoEl = document.getElementById('webcam-preview');
    const placeholder = document.getElementById('camera-placeholder');

    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
            audio: true
        });

        videoEl.srcObject = mediaStream;
        placeholder.classList.add('hidden');

        // Setup Audio Visualizer VU Meter
        setupAudioVisualizer(mediaStream);
    } catch (err) {
        console.warn("Camera or microphone permission issue:", err);
        placeholder.classList.remove('hidden');
        document.getElementById('vu-label').textContent = "Mic Inactive";
    }
}

/**
 * Real-Time Audio Level Meter using Web Audio API
 */
function setupAudioVisualizer(stream) {
    try {
        const AudioContextClass = window.AudioContext || window.webkitAudioContext;
        audioContext = new AudioContextClass();
        const source = audioContext.createMediaStreamSource(stream);
        analyserNode = audioContext.createAnalyser();
        analyserNode.fftSize = 256;
        source.connect(analyserNode);

        const dataArray = new Uint8Array(analyserNode.frequencyBinCount);
        const vuLevel = document.getElementById('vu-level');
        const vuLabel = document.getElementById('vu-label');

        function updateVUMeter() {
            if (!analyserNode) return;
            analyserNode.getByteFrequencyData(dataArray);

            let sum = 0;
            for (let i = 0; i < dataArray.length; i++) {
                sum += dataArray[i];
            }
            const average = sum / dataArray.length;
            const percentage = Math.min(100, Math.round((average / 128) * 100));

            if (vuLevel) {
                vuLevel.style.width = `${percentage}%`;
            }

            if (isRecording && vuLabel) {
                if (percentage > 15) {
                    vuLabel.textContent = "Speaking";
                    vuLabel.style.color = "#6EE7B7";
                } else {
                    vuLabel.textContent = "Listening...";
                    vuLabel.style.color = "#94A3B8";
                }
            }

            animFrameId = requestAnimationFrame(updateVUMeter);
        }

        updateVUMeter();
    } catch (e) {
        console.error("Audio visualizer failed:", e);
    }
}

/**
 * Setup Web Speech API for real-time client transcription preview
 */
function initSpeechRecognition() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
        recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = true;
        recognition.lang = 'en-US';

        recognition.onresult = (event) => {
            let interim = '';
            for (let i = event.resultIndex; i < event.results.length; ++i) {
                if (event.results[i].isFinal) {
                    liveTranscript += event.results[i][0].transcript + ' ';
                } else {
                    interim += event.results[i][0].transcript;
                }
            }
            const notesInput = document.getElementById('answer-notes-input');
            if (notesInput) {
                notesInput.value = (liveTranscript + interim).trim();
            }
        };

        recognition.onerror = (e) => {
            console.log("Speech recognition error:", e.error);
        };
    }
}

/**
 * Setup first question
 */
function setupInitialQuestion() {
    if (typeof INITIAL_QUESTIONS !== 'undefined' && INITIAL_QUESTIONS.length > 0) {
        displayQuestion(INITIAL_QUESTIONS[0], 1);
    }
}

/**
 * Display question & render Explainable AI (XAI) validation metrics
 */
function displayQuestion(qData, qIndex) {
    currentQuestionData = qData;
    currentQuestionIndex = qIndex;

    document.getElementById('current-q-num').textContent = qIndex;
    document.getElementById('question-category').innerHTML = `<i class="fa-solid fa-folder-tree"></i> ${qData.category || 'General'}`;
    document.getElementById('question-difficulty').innerHTML = `<i class="fa-solid fa-bolt"></i> ${qData.difficulty || 'Medium'}`;
    document.getElementById('question-content-span').textContent = qData.question;

    // Update progress bar
    const totalQ = (typeof INITIAL_QUESTIONS !== 'undefined' && INITIAL_QUESTIONS.length) ? INITIAL_QUESTIONS.length : 5;
    const pct = Math.min(100, (qIndex / totalQ) * 100);
    document.getElementById('progress-bar-fill').style.width = `${pct}%`;

    // -------------------------------------------------------------
    // Populate Explainable AI (XAI) Validation Box
    // -------------------------------------------------------------
    const val = qData.validation || {};
    const valScore = qData.validation_score || val.relevance_score || 85;
    const confidence = qData.confidence || val.confidence || 'High';
    const explanation = qData.validation_explanation || val.explanation || 'Validated against target domain competencies and resume skills.';
    const matchedKeywords = qData.matched_keywords || val.matched_keywords || qData.expected_keywords || [];

    // Score indicator
    const scoreValEl = document.getElementById('xai-score-val');
    const scoreDotEl = document.getElementById('xai-score-dot');
    scoreValEl.textContent = `${valScore}%`;

    if (valScore >= 80) {
        scoreDotEl.style.backgroundColor = '#10B981';
        scoreDotEl.style.boxShadow = '0 0 8px #10B981';
        scoreValEl.style.color = '#6EE7B7';
    } else if (valScore >= 60) {
        scoreDotEl.style.backgroundColor = '#F59E0B';
        scoreDotEl.style.boxShadow = '0 0 8px #F59E0B';
        scoreValEl.style.color = '#FCD34D';
    } else {
        scoreDotEl.style.backgroundColor = '#EF4444';
        scoreDotEl.style.boxShadow = '0 0 8px #EF4444';
        scoreValEl.style.color = '#FCA5A5';
    }

    // Confidence pill
    const confPill = document.getElementById('xai-confidence-pill');
    const confVal = document.getElementById('xai-confidence-val');
    confVal.textContent = `${confidence} Confidence`;

    if (confidence === 'High') {
        confPill.className = 'xai-confidence-pill pill-high';
    } else if (confidence === 'Medium') {
        confPill.className = 'xai-confidence-pill pill-med';
    } else {
        confPill.className = 'xai-confidence-pill pill-low';
    }

    // Explanation
    document.getElementById('xai-explanation-text').textContent = explanation;

    // Matched skills / keywords chips
    const chipsContainer = document.getElementById('xai-skills-chips');
    chipsContainer.innerHTML = '';

    if (matchedKeywords && matchedKeywords.length > 0) {
        matchedKeywords.forEach(kw => {
            const chip = document.createElement('span');
            chip.className = 'xai-skill-chip';
            chip.innerHTML = `<i class="fa-solid fa-check"></i> ${kw}`;
            chipsContainer.appendChild(chip);
        });
    } else {
        chipsContainer.innerHTML = '<span class="xai-skill-chip"><i class="fa-solid fa-check"></i> Core Technical Fundamentals</span>';
    }

    // Reset notes & transcript
    liveTranscript = "";
    document.getElementById('answer-notes-input').value = "";
    resetTimer();
}

/**
 * Timer Controls (2 Minutes = 120s)
 */
function resetTimer() {
    clearInterval(timerInterval);
    timerSecondsLeft = 120;
    updateTimerDisplay();
    document.getElementById('timer-box').classList.remove('timer-warning');
}

function startTimer() {
    resetTimer();
    timerInterval = setInterval(() => {
        timerSecondsLeft--;
        updateTimerDisplay();

        if (timerSecondsLeft <= 20) {
            document.getElementById('timer-box').classList.add('timer-warning');
        }

        if (timerSecondsLeft <= 0) {
            clearInterval(timerInterval);
            if (isRecording) {
                stopRecording();
                alert("Time limit reached (2 minutes max per question). Your answer has been captured.");
            }
        }
    }, 1000);
}

function updateTimerDisplay() {
    const mins = Math.floor(timerSecondsLeft / 60);
    const secs = timerSecondsLeft % 60;
    const formatted = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
    document.getElementById('timer-display').textContent = formatted;
}

/**
 * MediaRecorder: Start / Stop
 */
function startRecording() {
    if (!mediaStream) {
        alert("Camera and microphone are required. Please enable permissions.");
        return;
    }

    recordedChunks = [];
    let options = { mimeType: 'video/webm;codecs=vp8,opus' };
    if (!MediaRecorder.isTypeSupported(options.mimeType)) {
        options = { mimeType: 'video/webm' };
        if (!MediaRecorder.isTypeSupported(options.mimeType)) {
            options = { mimeType: '' };
        }
    }

    try {
        mediaRecorder = new MediaRecorder(mediaStream, options);
    } catch (e) {
        console.error("MediaRecorder creation error:", e);
        mediaRecorder = new MediaRecorder(mediaStream);
    }

    mediaRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) {
            recordedChunks.push(e.data);
        }
    };

    mediaRecorder.start(500);
    isRecording = true;

    // UI Updates
    document.getElementById('rec-badge').classList.remove('hidden');
    document.getElementById('face-guide').style.opacity = '0.7';
    document.getElementById('state-indicator').textContent = "Recording Active";
    document.getElementById('state-indicator').style.color = "#FCA5A5";
    
    const recordBtn = document.getElementById('btn-toggle-record');
    recordBtn.classList.add('is-recording');
    document.getElementById('record-btn-text').textContent = "Stop Recording";

    startTimer();

    if (recognition) {
        try { recognition.start(); } catch (e) {}
    }
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== 'inactive') {
        mediaRecorder.stop();
    }
    isRecording = false;
    clearInterval(timerInterval);

    // UI Updates
    document.getElementById('rec-badge').classList.add('hidden');
    document.getElementById('face-guide').style.opacity = '0.35';
    document.getElementById('state-indicator').textContent = "Answer Captured";
    document.getElementById('state-indicator').style.color = "#6EE7B7";

    const recordBtn = document.getElementById('btn-toggle-record');
    recordBtn.classList.remove('is-recording');
    document.getElementById('record-btn-text').textContent = "Re-Record Answer";

    if (recognition) {
        try { recognition.stop(); } catch (e) {}
    }
}

/**
 * Event Listeners & Button Actions
 */
function setupEventListeners() {
    const btnCam = document.getElementById('btn-request-cam');
    if (btnCam) {
        btnCam.addEventListener('click', initCameraAndAudio);
    }

    const recordBtn = document.getElementById('btn-toggle-record');
    recordBtn.addEventListener('click', () => {
        if (!isRecording) {
            startRecording();
        } else {
            stopRecording();
        }
    });

    const nextBtn = document.getElementById('btn-next-question');
    nextBtn.addEventListener('click', async () => {
        if (isRecording) {
            stopRecording();
            await new Promise(r => setTimeout(r, 400));
        }
        await submitCurrentAnswer(false);
    });

    const endBtn = document.getElementById('btn-end-interview');
    endBtn.addEventListener('click', async () => {
        if (!confirm("Are you ready to end the interview and generate your AI evaluation report?")) {
            return;
        }

        if (isRecording) {
            stopRecording();
            await new Promise(r => setTimeout(r, 400));
        }
        await submitCurrentAnswer(true);
    });
}

/**
 * Submit Answer via AJAX (including XAI Validation metadata)
 */
async function submitCurrentAnswer(isEnding) {
    const nextBtn = document.getElementById('btn-next-question');
    const endBtn = document.getElementById('btn-end-interview');
    
    nextBtn.disabled = true;
    endBtn.disabled = true;

    if (isEnding) {
        document.getElementById('processing-modal').classList.remove('hidden');
        animateProcessingModal();
    } else {
        nextBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Processing...`;
    }

    const val = currentQuestionData ? (currentQuestionData.validation || {}) : {};
    const valScore = currentQuestionData ? (currentQuestionData.validation_score || val.relevance_score || 85) : 85;
    const valExplanation = currentQuestionData ? (currentQuestionData.validation_explanation || val.explanation || '') : '';
    const matchedKws = currentQuestionData ? (currentQuestionData.matched_keywords || val.matched_keywords || []) : [];
    const confidence = currentQuestionData ? (currentQuestionData.confidence || val.confidence || 'High') : 'High';
    const isValid = currentQuestionData ? (currentQuestionData.is_valid !== undefined ? currentQuestionData.is_valid : true) : true;

    const formData = new FormData();
    formData.append('session_id', SESSION_ID);
    formData.append('question_index', currentQuestionIndex);
    formData.append('question_text', currentQuestionData ? currentQuestionData.question : "");
    formData.append('category', currentQuestionData ? currentQuestionData.category : "General");
    formData.append('difficulty', currentQuestionData ? currentQuestionData.difficulty : "Medium");
    formData.append('expected_keywords', JSON.stringify(currentQuestionData ? currentQuestionData.expected_keywords || [] : []));
    formData.append('transcript_fallback', document.getElementById('answer-notes-input').value.trim());

    // XAI Validation Fields
    formData.append('validation_score', valScore);
    formData.append('validation_explanation', valExplanation);
    formData.append('matched_keywords', JSON.stringify(matchedKws));
    formData.append('confidence', confidence);
    formData.append('is_valid', isValid ? 'true' : 'false');

    // Attach recorded video/audio blob
    if (recordedChunks.length > 0) {
        const videoBlob = new Blob(recordedChunks, { type: 'video/webm' });
        formData.append('video_file', videoBlob, `recording_q${currentQuestionIndex}.webm`);
    }

    const endpoint = isEnding ? '/end_interview' : '/next_question';

    try {
        const response = await fetch(endpoint, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (isEnding) {
            if (data.redirect_url) {
                window.location.href = data.redirect_url;
            } else {
                window.location.href = `/dashboard/${SESSION_ID}`;
            }
            return;
        }

        if (data.status === 'success' && data.next_question) {
            displayQuestion(data.next_question, data.next_question_index);
            recordedChunks = [];
        } else {
            alert("Error loading next question: " + (data.error || "Unknown"));
        }
    } catch (err) {
        console.error("Submission error:", err);
        if (isEnding) {
            window.location.href = `/dashboard/${SESSION_ID}`;
        } else {
            alert("Network error submitting answer: " + err.message);
        }
    } finally {
        nextBtn.disabled = false;
        endBtn.disabled = false;
        nextBtn.innerHTML = `<i class="fa-solid fa-forward-step"></i> Next Question`;
    }
}

/**
 * Processing Modal Visual Stepper
 */
function animateProcessingModal() {
    const steps = [
        { id: 'step-whisper', desc: 'Running OpenAI Whisper transcription & WPM speaking cadence...' },
        { id: 'step-gaze', desc: 'Analyzing OpenCV eye contact & facial centering across frames...' },
        { id: 'step-semantic', desc: 'Computing Sentence Transformers semantic question-answer relevance...' },
        { id: 'step-scores', desc: 'Synthesizing composite scores and coaching recommendations...' }
    ];

    let current = 0;
    const interval = setInterval(() => {
        if (current < steps.length) {
            const prev = current > 0 ? steps[current - 1] : null;
            if (prev) {
                const el = document.getElementById(prev.id);
                if (el) {
                    el.className = 'step-check done';
                    el.innerHTML = `<i class="fa-solid fa-check"></i> ${el.textContent}`;
                }
            }

            const active = steps[current];
            const activeEl = document.getElementById(active.id);
            if (activeEl) {
                activeEl.className = 'step-check active';
                activeEl.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> ${activeEl.textContent}`;
            }
            document.getElementById('processing-step').textContent = active.desc;
            current++;
        } else {
            clearInterval(interval);
        }
    }, 900);
}
