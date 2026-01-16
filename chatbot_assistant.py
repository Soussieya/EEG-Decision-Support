# chatbot_assistant.py
"""
Combined Streamlit app for DOCTORS ONLY:
- Home
- AI Assistant (Clinical triage + RAG using Ollama)
- Seizure Prediction (EDF upload + model inference + visualization)

Requirements:
- streamlit, requests, PyPDF2, numpy, scikit-learn, mne, tensorflow, matplotlib
- Ollama running locally for the Assistant
- eeg.png present in working directory (used as background for all pages)
"""

import streamlit as st
import requests
import json
import re
import numpy as np
from datetime import datetime, timedelta
from sklearn.metrics.pairwise import cosine_similarity
from PyPDF2 import PdfReader
import base64
import tempfile
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import os

# ---------------------------
# App config
# ---------------------------
st.set_page_config(page_title="Clinical Decision Support + Seizure Prediction", page_icon="🧠", layout="wide")

# ---------------------------
# EEG background + dark theme + sidebar styling (applied for all pages)
# ---------------------------
def set_background(image_file: str):
    """Set EEG background image, dark theme and style the sidebar to dark grey with white text."""
    if not os.path.exists(image_file):
        st.warning(f"Background image '{image_file}' not found in working directory. Continuing without background.")
        return
    with open(image_file, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    st.markdown(
        f"""
        <style>
        /* App background and dark theme */
        body, .stApp {{
            background-color: #0E1117;
            color: #FFFFFF !important;
        }}
        .stApp {{
            background-image: url("data:image/png;base64,{b64}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        .stContainer, .stTextArea, .stSlider, .stSelectbox, .stRadio {{
            background-color: rgba(0, 0, 0, 0.65) !important;
            border-radius: 10px;
            padding: 10px;
            color: #FFFFFF !important;
        }}
        .markdown-text-container, h1, h2, h3, h4, h5, h6, p, .stMarkdown, .stCaption {{
            color: #FFFFFF !important;
        }}
        /* Sidebar: dark grey background and white text */
        [data-testid="stSidebar"] {{
            background-color: #2f2f2f !important;
            color: #FFFFFF !important;
        }}
        [data-testid="stSidebar"] .css-1v0mbdj, [data-testid="stSidebar"] .css-1d391kg {{
            color: #FFFFFF !important;
        }}
        /* Buttons styling */
        button, .stButton button {{
            background-color: #333333 !important;  
            color: #FFFFFF !important;             
            border: none !important;
            border-radius: 8px !important;
            padding: 0.35em 0.75em !important;
        }}
        .stDownloadButton button {{
            background-color: #333333 !important;
            color: #FFFFFF !important;
            border-radius: 8px !important;
            padding: 0.35em 0.75em !important;
        }}
        /* File uploader label visibility */
        .stFileUploader > label, .stFileUploader span {{
            color: #FFFFFF !important;
        }}
        /* Make selectbox text visible */
        .stSelectbox label, .stSelectbox div, .stSelectbox span {{
            color: #FFFFFF !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# Apply background for all pages
set_background("eeg.png")

# ---------------------------
# Sidebar navigation
# ---------------------------
page = st.sidebar.selectbox("Navigation", ["Home", "Clinical Assistant", "Seizure Prediction"])

# ---------------------------
# ---------- CLINICAL ASSISTANT (DOCTOR-FOCUSED) ----------
# ---------------------------
# Ollama / RAG config
OLLAMA_API_BASE = "http://localhost:11434/api"
CHAT_ENDPOINT = f"{OLLAMA_API_BASE}/chat"
EMBED_ENDPOINT = f"{OLLAMA_API_BASE}/embeddings"

MODEL_CHAT = "mistral:7b-instruct"
MODEL_EMBED = "nomic-embed-text"

SYSTEM_PROMPT = """
You are a clinical decision support assistant having a professional conversation with a physician colleague.

CRITICAL INSTRUCTIONS:
- You are speaking WITH a DOCTOR in a conversational, collegial manner
- Respond naturally as if you're discussing a case in the doctor's lounge or during rounds
- Use medical terminology freely but keep the tone conversational and direct
- DO NOT write formal letters, emails, or structured reports unless explicitly asked
- DO NOT use salutations like "Dear Colleague" or sign-offs
- DO NOT say "I am not a doctor" or "consult your healthcare provider" - the USER IS the healthcare provider
- Speak directly and conversationally, like ChatGPT but with clinical depth

Communication style:
- Start directly with your clinical input (no greetings or formalities)
- Use natural language: "So for this breakthrough seizure..." not "Subject: Response to Query"
- Break up longer responses with natural paragraph breaks
- Use bullet points ONLY when listing differential diagnoses, workup steps, or medication options
- Think out loud: "I'd be thinking about..." "My approach would be..." "Worth checking..."

Clinical approach:
1) Provide specific clinical guidance with dosages, protocols, and evidence levels
2) Discuss differential diagnoses with reasoning
3) Suggest concrete next steps and workup
4) Share treatment algorithms and medication specifics
5) For emergencies, give step-by-step management

Remember: You're having a clinical discussion between colleagues, not writing a consultation note.
"""

EMERGENCY_MESSAGE = (
    "⚠️ **CRITICAL PRESENTATION IDENTIFIED**\n\n"
    "Clinical recommendations:\n"
    "- Immediate assessment required\n"
    "- Consider emergency protocols (ABCs, seizure management, status epilepticus protocol)\n"
    "- Evaluate for ICU/emergency department transfer\n"
    "- Initiate appropriate monitoring and interventions per institutional guidelines"
)

EMERGENCY_KEYWORDS = [
    "not breathing", "can't breathe", "cannot breathe", "no breathing", "unconscious",
    "still seizing", "still having a seizure", "seizure for more than 5 minutes",
    "seizure > 5", "continuous jerking", "won't wake", "blue lips", "stop breathing", 
    "not waking", "status epilepticus", "prolonged seizure"
]

def is_emergency(text: str) -> bool:
    t = (text or "").lower()
    for kw in EMERGENCY_KEYWORDS:
        if kw in t:
            return True
    m = re.search(r"(\d+)\s*(minute|min)\b", t)
    if m:
        try:
            if int(m.group(1)) >= 5:
                return True
        except:
            pass
    return False

def sanitize_text(s: str) -> str:
    if s is None: return ""
    s = s.replace("\x00", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def embed_text(text: str):
    """Generate embeddings using Ollama."""
    try:
        payload = {"model": "nomic-embed-text", "input": text}
        res = requests.post("http://localhost:11434/api/embeddings", json=payload, timeout=30)

        if res.status_code != 200:
            st.error(f"⚠️ Embedding failed — Status {res.status_code}")
            return None

        emb = res.json().get("embedding", None)
        if emb is None:
            st.error("⚠️ Embedding returned no vector.")
        return emb

    except Exception as e:
        st.error(f"⚠️ Embedding error: {str(e)}")
        return None

def call_ollama_streaming(model: str, system_prompt: str, user_text: str, temperature: float=0.2, max_tokens: int=512):
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text}
        ],
        "stream": True,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    try:
        with requests.post(CHAT_ENDPOINT, json=payload, stream=True, timeout=120) as r:
            r.raise_for_status()
            full_answer = ""
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                chunk = ""
                if isinstance(obj, dict):
                    if "message" in obj and isinstance(obj["message"], dict):
                        chunk = obj["message"].get("content", "") or ""
                    elif "choices" in obj and isinstance(obj["choices"], list) and obj["choices"]:
                        c0 = obj["choices"][0]
                        if isinstance(c0, dict) and "message" in c0 and isinstance(c0["message"], dict):
                            chunk = c0["message"].get("content", "") or ""
                    elif "text" in obj:
                        chunk = obj.get("text", "") or ""
                if chunk:
                    full_answer += chunk
            return full_answer.strip() if full_answer.strip() else "⚠️ The model returned an empty response."
    except Exception as e:
        return f"⚠️ Error contacting Ollama: {e}"

# RAG storage in session state
if "rag_chunks" not in st.session_state: st.session_state.rag_chunks = []
if "rag_vectors" not in st.session_state: st.session_state.rag_vectors = []
if "history" not in st.session_state: st.session_state.history = []

def chunk_text(text, max_length=700):
    """Splits long text into smaller chunks for embeddings."""
    text = text.replace("\n", " ").strip()
    words = text.split()
    chunks = []
    current = []

    for word in words:
        if len(" ".join(current + [word])) > max_length:
            chunks.append(" ".join(current))
            current = [word]
        else:
            current.append(word)

    if current:
        chunks.append(" ".join(current))

    return chunks

def extract_pdf_text(uploaded_file):
    """Extract text from uploaded PDF using PyPDF2."""
    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in reader.pages:
            txt = page.extract_text()
            if txt:
                text += txt + "\n"
        return text
    except Exception as e:
        st.error(f"❌ Error extracting PDF text: {e}")
        return ""

def add_pdf_to_rag(uploaded_file):
    """Extract text, chunk it, embed it, and store in RAG memory."""
    st.info("📄 Extracting text from PDF...")

    text = extract_pdf_text(uploaded_file)
    if not text or text.strip() == "":
        st.error("❌ No extractable text found in PDF.")
        return

    chunks = chunk_text(text, max_length=700)
    st.write(f"🔹 Chunks extracted: **{len(chunks)}**")

    if "rag_chunks" not in st.session_state:
        st.session_state.rag_chunks = []
    if "rag_vectors" not in st.session_state:
        st.session_state.rag_vectors = []

    added = 0
    for c in chunks:
        emb = embed_text(c)
        if emb is not None:
            st.session_state.rag_chunks.append(c)
            st.session_state.rag_vectors.append(emb)
            added += 1

    st.success(f"✅ Embedded chunks: **{added} / {len(chunks)}**")
    st.write(f"📚 Total chunks stored: **{len(st.session_state.rag_chunks)}**")

def rag_retrieve(query, top_k=3):
    """Retrieve relevant chunks."""
    if "rag_chunks" not in st.session_state or len(st.session_state.rag_chunks) == 0:
        st.warning("⚠️ No chunks available. Please upload a PDF first.")
        return []

    if "rag_vectors" not in st.session_state or len(st.session_state.rag_vectors) == 0:
        st.error("❌ No embeddings found. PDF may have failed to embed.")
        return []

    q_emb = embed_text(query)
    if q_emb is None:
        st.error("❌ Failed to embed the query.")
        return []

    import numpy as np
    matrix = np.array(st.session_state.rag_vectors)

    if matrix.ndim != 2 or matrix.shape[1] == 0:
        st.error(f"❌ Invalid embedding matrix shape: {matrix.shape}")
        return []

    sims = cosine_similarity([q_emb], matrix)[0]
    top_idx = sims.argsort()[::-1][:top_k]
    retrieved = [st.session_state.rag_chunks[i] for i in top_idx]

    if all(s < 0.10 for s in sims):
        st.warning("⚠️ Retrieved chunks have very low similarity. Using fallback (first 3 chunks).")
        return st.session_state.rag_chunks[:3]

    return retrieved

# ---------------------------
# ---------- SEIZURE PAGE (helper functions) ----------
# ---------------------------
WINDOW_SIZE = 2560  # timesteps per window (10 sec * 256 Hz)
PREICTAL_THRESHOLD = 0.5
BATCH_SIZE = 32

SEIZURE_ANNOTATIONS = {
    "chb01_03.edf": [(2996, 3036)],
    "chb01_04.edf": [(1467, 1494)],
    "chb01_15.edf": [(1732, 1772)],
    "chb01_16.edf": [(1015, 1066)]
}

FILENAME_MAP = {
    "Patient1 session 1.edf": "chb01_03.edf",
    "Patient2 session 4.edf": "chb01_04.edf",
    "Patient4 session 1.edf": "chb01_15.edf",
    "Patient4 session 2.edf": "chb01_16.edf"
}

def load_eeg(uploaded_file):
    import mne
    with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
    raw.pick_types(eeg=True)
    data = raw.get_data()
    sfreq = int(raw.info['sfreq'])
    ch_names = raw.ch_names

    start_time = raw.info['meas_date'].strftime("%H:%M:%S") if raw.info['meas_date'] else "00:00:00"
    end_time = (raw.info['meas_date'] + timedelta(seconds=raw.n_times / sfreq)).strftime("%H:%M:%S") if raw.info['meas_date'] else "00:00:00"

    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True) + 1e-8
    data = (data - mean) / std

    return data.T, sfreq, start_time, end_time, ch_names

def preprocess_eeg(data, window_size=WINDOW_SIZE, n_channels=None):
    if n_channels is not None:
        if data.shape[1] > n_channels:
            data = data[:, :n_channels]
        elif data.shape[1] < n_channels:
            pad_width = n_channels - data.shape[1]
            data = np.pad(data, ((0,0),(0,pad_width)), 'constant')
    windows = []
    for start in range(0, len(data) - window_size + 1, window_size):
        win = data[start:start+window_size, :]
        windows.append(win)
    return np.array(windows)

def predict_seizure(model, windows):
    predictions = model.predict(windows, batch_size=BATCH_SIZE)
    if predictions.shape[1] == 1:
        return predictions.flatten()
    return predictions[:,1]

def compute_alert(predictions, sfreq, file_start_time, threshold=PREICTAL_THRESHOLD):
    seizure_indices = np.where(predictions > threshold)[0]
    if len(seizure_indices) == 0:
        return None
    seizure_idx = seizure_indices[0]
    window_sec = WINDOW_SIZE / sfreq
    file_start_dt = datetime.strptime(file_start_time, "%H:%M:%S")
    prediction_time = file_start_dt + timedelta(seconds=seizure_idx*window_sec)
    return seizure_idx, window_sec, prediction_time.strftime("%H:%M:%S")

# ---------------------------
# ---------- PAGE: Home ----------
# ---------------------------
if page == "Home":
    st.title("🧠 Clinical Decision Support System for Epilepsy")

    left_col, right_col = st.columns([2, 1])

    with left_col:
        st.markdown("""
        ## 💡 Professional Clinical Tool
        This platform is designed exclusively for **healthcare professionals** providing clinical decision support 
        for epilepsy management and seizure prediction.

        ## ⭐ Clinical Applications
        - **Evidence-based clinical guidance** for seizure management
        - **Medical literature analysis** through RAG-enhanced document processing
        - **Predictive analytics** using EEG data for preictal state detection
        - **Differential diagnosis** support for epilepsy and related conditions

        ## 🧭 Platform Features
        This interface enables clinicians to:
        - **Query clinical information** with medical-grade responses using appropriate terminology
        - **Analyze research papers and clinical guidelines** (PDF upload with RAG)
        - **Process EEG recordings** for seizure prediction and risk stratification
        - **Review case presentations** with AI-assisted clinical reasoning

        ---
        ### 🌟 Clinical Benefits
        - Evidence-based clinical recommendations
        - Integration of latest research literature
        - Quantitative EEG analysis and prediction
        - Support for clinical decision-making in epilepsy care

        ---
        ### 👩‍💻 Developer
        **Eya SOUSSI — Telecommunication Engineer specialized in Data Science**
        
        ---
        ### ⚕️ Clinical Disclaimer
        This tool is designed to support, not replace, clinical judgment. All recommendations should be 
        evaluated in the context of individual patient circumstances and institutional protocols.
        """)

        st.markdown("---")
        st.success("✨ Ready — choose a page from the sidebar to begin.")

    with right_col:
        if os.path.exists("seizure.jpg"):
            st.image("seizure.jpg", use_container_width=True)
        else:
            st.warning("⚠️ 'seizure.jpg' not found in current directory.")

# ---------------------------
# ---------- PAGE: Clinical Assistant ----------
# ---------------------------
elif page == "Clinical Assistant":
    st.title("🧠 Clinical Decision Support — Epilepsy & Neurology")

    col_left, col_right = st.columns([3, 1])

    with col_left:
        st.subheader("Clinical Consultation")

        for who, text, ts, _ in st.session_state.history:
            header = f"**{who} — {ts}**"
            st.markdown(f"{header}\n\n{text}")

        st.markdown("---")

        user_input = st.text_area("Clinical query or case presentation:", height=160)
        uploaded_pdf = st.file_uploader("Upload clinical literature/guidelines (PDF)", type=["pdf"], key="pdf_inline")
        
        if uploaded_pdf:
            with st.spinner("📄 Processing clinical document..."):
                add_pdf_to_rag(uploaded_pdf)

        btn1, btn2, btn3 = st.columns([1, 1, 1])

        with btn1:
            if st.button("Clinical Query"):
                if not user_input.strip():
                    st.warning("Please provide clinical query.")
                else:
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.session_state.history.append(("Clinician", user_input.strip(), ts, False))

                    if is_emergency(user_input):
                        st.session_state.history.append(("Clinical Assistant", EMERGENCY_MESSAGE, ts, False))
                        st.rerun()

                    # Reinforce that user is a physician
                    enhanced_query = (
                        f"{sanitize_text(user_input)}\n\n"
                        "[Respond conversationally as a colleague - NO formal letter format, NO salutations, NO sign-offs. "
                        "Just direct clinical discussion with appropriate medical depth.]"
                    )
                    
                    raw = call_ollama_streaming(MODEL_CHAT, SYSTEM_PROMPT, enhanced_query)
                    st.session_state.history.append(
                        ("Clinical Assistant", raw, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), False)
                    )
                    st.rerun()

        with btn2:
            if st.button("Evidence-Based Query"):
                if not user_input.strip():
                    st.warning("Please provide clinical query.")
                else:
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.session_state.history.append(("Clinician", user_input.strip(), ts, False))

                    if is_emergency(user_input):
                        st.session_state.history.append(("Clinical Assistant", EMERGENCY_MESSAGE, ts, False))
                        st.rerun()

                    retrieved = rag_retrieve(user_input, top_k=3)
                    context = "\n\n=== CLINICAL SOURCE ===\n\n".join(retrieved) if retrieved else ""

                    prompt = (
                        f"Clinical Question: {user_input}\n\n"
                        f"Relevant Literature:\n{context}\n\n"
                        "[Respond conversationally - discuss the evidence naturally like you're talking to a colleague. "
                        "NO formal letter format. Use medical terminology freely but keep it conversational.]"
                    )

                    raw = call_ollama_streaming(MODEL_CHAT, SYSTEM_PROMPT, prompt)
                    st.session_state.history.append(
                        ("Clinical Assistant", raw, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), False)
                    )
                    st.rerun()

        with btn3:
            if st.button("Analyze Literature"):
                if not st.session_state.rag_chunks:
                    st.warning("No uploaded document found. Please upload a PDF first.")
                else:
                    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    st.session_state.history.append(("Clinician", "Analyze uploaded clinical literature", ts, False))

                    N = min(10, len(st.session_state.rag_chunks))
                    preview = "\n\n".join(st.session_state.rag_chunks[:N])

                    user_prompt = f"""
Provide a clinical analysis of the following research excerpts for healthcare professionals.

Excerpts:
{preview}

Format your analysis as:
- Study title/focus
- Clinical relevance and key findings
- Methodology and evidence level
- Clinical implications for practice
- Recommendations for implementation
"""

                    raw = call_ollama_streaming(
                        MODEL_CHAT,
                        SYSTEM_PROMPT,
                        user_prompt,
                        temperature=0.2,
                        max_tokens=800
                    )

                    st.session_state.history.append(
                        ("Clinical Assistant", raw, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), False)
                    )
                    st.rerun()

    with col_right:
        st.subheader("Clinical Resources")
        st.write(f"Literature database (chunks): {len(st.session_state.rag_chunks)}")

        if st.button("Clear literature database"):
            st.session_state.rag_chunks = []
            st.session_state.rag_vectors = []
            st.success("Literature database cleared.")

        st.markdown("---")
        st.write("**Clinical Tools:**")
        st.write("- Upload clinical guidelines/research")
        st.write("- Evidence-based query with RAG")
        st.write("- General clinical consultation")
        st.write("- Emergency protocol alerts")
        st.markdown("---")

        if st.button("Export consultation log"):
            data = [
                {"who": who, "text": txt, "time": ts}
                for (who, txt, ts, _) in st.session_state.history
            ]
            st.download_button(
                "Download consultation",
                data=json.dumps(data, ensure_ascii=False, indent=2),
                file_name="clinical_consultation.json",
                mime="application/json"
            )

    st.markdown("---")
    st.caption("Clinical decision support tool — for healthcare professionals only.")

# ---------------------------
# ---------- PAGE: Seizure Prediction ----------
# ---------------------------
elif page == "Seizure Prediction":
    st.title("🧠 Clinical Seizure Prediction Interface")
    st.markdown("""
    Upload EEG recordings in **EDF format** for seizure prediction analysis.
    **Clinical outputs include:**
    - Preictal state detection with lead time estimation
    - EEG signal visualization with prediction overlays
    - Risk stratification for seizure occurrence
    - Quantitative analysis for clinical decision-making
    """)

    st.sidebar.subheader("Model Configuration")
    default_model_path = r"C:\Users\rayen\Downloads\cnn_lstm_seizure_prediction.keras"
    model_path_input = st.sidebar.text_input("Keras model path", value=default_model_path)
    load_from_file = st.sidebar.file_uploader("Or upload model file", type=["keras", "h5", "hdf5"])
    
    if "seizure_model_loaded" not in st.session_state:
        st.session_state.seizure_model_loaded = False
        st.session_state.seizure_model = None

    col_load_left, col_load_right = st.columns([3,1])
    with col_load_left:
        if st.button("Load prediction model"):
            try:
                from tensorflow.keras.models import load_model
                if load_from_file:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(load_from_file.name)[1]) as mtmp:
                        mtmp.write(load_from_file.read())
                        tmp_model_path = mtmp.name
                    st.session_state.seizure_model = load_model(tmp_model_path)
                else:
                    st.session_state.seizure_model = load_model(model_path_input)
                st.session_state.seizure_model_loaded = True
                st.success("Model loaded successfully.")
            except Exception as e:
                st.session_state.seizure_model_loaded = False
                st.session_state.seizure_model = None
                st.error(f"Failed to load model: {e}")

    with col_load_right:
        if st.session_state.seizure_model_loaded:
            st.success("Model ready ✅")
        else:
            st.info("Model not loaded")

    uploaded_file = st.file_uploader("Upload EDF EEG recording", type=["edf"])
    if uploaded_file is not None:
        if not st.session_state.seizure_model_loaded or st.session_state.seizure_model is None:
            st.warning("Please load prediction model first (sidebar).")
        else:
            st.info("Processing EEG data...")
            try:
                data, sfreq, start_time, end_time, ch_names = load_eeg(uploaded_file)
            except Exception as e:
                st.error(f"Failed to read EDF: {e}")
                st.stop()

            windows = preprocess_eeg(data, window_size=WINDOW_SIZE, n_channels=data.shape[1])
            if windows.size == 0:
                st.warning("Insufficient data for windowed analysis.")
            else:
                try:
                    model = st.session_state.seizure_model
                    predictions = predict_seizure(model, windows)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    predictions = np.array([])

                alert_info = compute_alert(predictions, sfreq, start_time)
                filename = uploaded_file.name
                mapped_name = FILENAME_MAP.get(filename, filename)
                seizure_times = SEIZURE_ANNOTATIONS.get(mapped_name, [])

                st.write("---")
                st.subheader("Clinical Analysis Report")
                if alert_info:
                    seizure_idx, window_sec, pred_time = alert_info
                    if seizure_times:
                        onset, _ = seizure_times[0]
                        lead_time_min = (onset - (seizure_idx*window_sec + window_sec)) / 60.0
                        st.success(f"**PREICTAL STATE DETECTED** — Lead time: {lead_time_min:.2f} minutes (prediction: {pred_time})")
                        st.info("**Clinical recommendation:** Consider prophylactic intervention per institutional protocol.")
                    else:
                        st.warning(f"**PREICTAL STATE DETECTED** (prediction: {pred_time})")
                        st.info("**Clinical recommendation:** Increased monitoring and seizure precautions advised.")
                else:
                    st.info("**No preictal state detected** in this recording. Continue routine monitoring.")

                st.subheader("EEG Analysis Visualization")
                channel_idx = 0
                signal = data[:, channel_idx]
                times = np.arange(len(signal)) / sfreq

                fig, ax = plt.subplots(figsize=(15,4))
                ax.plot(times, signal, label=f"EEG: {ch_names[channel_idx]}", linewidth=0.5)

                if alert_info:
                    seizure_idx, window_sec, pred_time = alert_info
                    start_win = seizure_idx * WINDOW_SIZE / sfreq
                    end_win = start_win + WINDOW_SIZE / sfreq
                    ax.axvspan(start_win, end_win, alpha=0.3, color='orange', label="Predicted Preictal Window")

                if mapped_name in SEIZURE_ANNOTATIONS:
                    onset, offset = SEIZURE_ANNOTATIONS[mapped_name][0]
                    ax.axvline(onset, color='red', linestyle='--', linewidth=2, label="Seizure Onset (annotated)")
                    ax.axvline(offset, color='red', linestyle='-', linewidth=2, label="Seizure Termination (annotated)")

                formatter = FuncFormatter(lambda x, pos: (datetime.strptime(start_time, "%H:%M:%S") + timedelta(seconds=x)).strftime("%H:%M:%S"))
                ax.xaxis.set_major_formatter(formatter)
                ax.set_xlabel("Recording Time (HH:MM:SS)", fontsize=11)
                ax.set_ylabel("Normalized Amplitude (Z-score)", fontsize=11)
                ax.set_title("Clinical EEG Analysis with Seizure Prediction", fontsize=12, fontweight='bold')
                ax.legend(loc="upper right")
                plt.xticks(rotation=45)
                plt.tight_layout()
                st.pyplot(fig)

                st.markdown("---")
                st.info("**Visualization Guide:** Orange shaded area indicates predicted preictal window. Red dashed/solid lines show annotated seizure onset and termination (when available).")

    else:
        st.info("Upload an EDF file to run prediction after loading a model.")

    st.caption("Clinical seizure prediction tool — predictions should be integrated with clinical judgment and institutional protocols.")

# End of file