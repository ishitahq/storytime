import streamlit as st
import requests
import os
from dotenv import load_dotenv
import time
from audio_recorder_streamlit import audio_recorder
import tempfile
from gtts import gTTS
import base64
import speech_recognition as sr
from pydub import AudioSegment

# --- CONFIGURATION ---
load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")
IMAGE_API_URL = "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-xl-base-1.0"
FASTAPI_URL = "http://127.0.0.1:8000/query"

# Language configurations
LANGUAGES = {
    "English": {"code": "en", "name": "English"},
    "Spanish": {"code": "es", "name": "Español"},
    "French": {"code": "fr", "name": "Français"},
    "German": {"code": "de", "name": "Deutsch"},
    "Hindi": {"code": "hi", "name": "हिन्दी"},
    "Chinese": {"code": "zh-CN", "name": "中文"},
    "Japanese": {"code": "ja", "name": "日本語"},
    "Korean": {"code": "ko", "name": "한국어"},
    "Italian": {"code": "it", "name": "Italiano"},
    "Portuguese": {"code": "pt", "name": "Português"}
}

# --- CUSTOM CSS ---
def load_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');
        
        * {
            font-family: 'Space Grotesk', sans-serif;
        }
        
        /* Hide deploy button and menu */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .stDeployButton {display: none;}
        header {visibility: hidden;}
        
        /* Animated background */
        .stApp {
            background: linear-gradient(135deg, #000000 0%, #1a1a1a 50%, #000000 100%);
            background-size: 200% 200%;
            animation: bgMove 15s ease infinite;
        }
        
        @keyframes bgMove {
            0%, 100% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
        }
        
        /* Floating orbs */
        .stApp::before {
            content: '';
            position: fixed;
            width: 100%;
            height: 100%;
            top: 0;
            left: 0;
            background: 
                radial-gradient(circle at 20% 30%, rgba(255, 255, 255, 0.05) 0%, transparent 40%),
                radial-gradient(circle at 80% 70%, rgba(255, 255, 255, 0.04) 0%, transparent 40%);
            animation: orbFloat 20s ease-in-out infinite;
            pointer-events: none;
        }
        
        @keyframes orbFloat {
            0%, 100% { transform: translate(0, 0); }
            50% { transform: translate(20px, -20px); }
        }
        
        /* Title */
        h1 {
            color: #ffffff !important;
            text-align: center !important;
            font-size: 4rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.03em !important;
            margin-bottom: 0.5rem !important;
            text-shadow: 0 0 40px rgba(255, 255, 255, 0.3);
        }
        
        /* Subtitle */
        .subtitle {
            text-align: center;
            color: rgba(255, 255, 255, 0.5);
            font-size: 1.1rem;
            margin-bottom: 2rem;
            letter-spacing: 0.1em;
        }
        
        /* Selectbox container */
        .stSelectbox {
            max-width: 400px;
            margin: 0 auto 1rem auto;
        }
        
        .stSelectbox label {
            color: rgba(255, 255, 255, 0.7) !important;
            font-weight: 500 !important;
            text-align: center;
            display: block;
        }
        
        .stSelectbox div[data-baseweb="select"] {
            background: rgba(255, 255, 255, 0.05);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(255, 255, 255, 0.15);
            border-radius: 12px;
        }
        
        .stSelectbox div[data-baseweb="select"]:hover {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.25);
        }

        /* Settings row for model and language */
        .settings-row {
            display: flex;
            justify-content: center;
            gap: 2rem;
            margin-bottom: 2rem;
        }
        
        /* Chat messages */
        .stChatMessage {
            background: rgba(255, 255, 255, 0.04) !important;
            backdrop-filter: blur(20px) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 20px !important;
            padding: 1.5rem !important;
            margin: 1rem 0 !important;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4) !important;
            transition: all 0.3s ease;
        }
        
        .stChatMessage:hover {
            background: rgba(255, 255, 255, 0.06) !important;
            border: 1px solid rgba(255, 255, 255, 0.15) !important;
            transform: translateY(-2px);
        }
        
        /* Avatar styling */
        [data-testid="stChatMessageAvatarUser"] {
            background: linear-gradient(135deg, #ffffff, #b0b0b0) !important;
        }
        
        [data-testid="stChatMessageAvatarAssistant"] {
            background: linear-gradient(135deg, #d0d0d0, #707070) !important;
        }
        
        /* Message text */
        [data-testid="stChatMessageContent"] {
            color: rgba(255, 255, 255, 0.95) !important;
            font-size: 1.05rem;
            line-height: 1.7;
        }
        
        /* Chat input container - FIXED AT BOTTOM */
        .stChatInputContainer {
            position: fixed !important;
            bottom: 0 !important;
            left: 0 !important;
            right: 0 !important;
            background: rgba(0, 0, 0, 0.9) !important;
            backdrop-filter: blur(20px) !important;
            border-top: 1px solid rgba(255, 255, 255, 0.15) !important;
            padding: 1rem !important;
            z-index: 999 !important;
            margin: 0 !important;
        }
        
        .stChatInputContainer > div {
            max-width: 850px !important;
            margin: 0 auto !important;
            padding-right: 60px !important;
        }
        
        .stChatInputContainer input {
            color: #ffffff !important;
            font-size: 1rem !important;
            background: rgba(255, 255, 255, 0.05) !important;
            border: 1px solid rgba(255, 255, 255, 0.15) !important;
            border-radius: 12px !important;
            padding: 0.75rem 1rem !important;
        }
        
        .stChatInputContainer input::placeholder {
            color: rgba(255, 255, 255, 0.4) !important;
        }

        /* Add padding to bottom of chat to avoid overlap with fixed input */
        [data-testid="stChatMessageContainer"] {
            padding-bottom: 120px !important;
        }

        /* Main content area */
        .main .block-container {
            padding-bottom: 150px !important;
        }
        
        /* Images */
        img {
            border-radius: 16px !important;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.6) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            max-width: 450px !important;
            transition: transform 0.3s ease;
        }
        
        img:hover {
            transform: scale(1.02);
        }
        
        /* Alerts */
        .stAlert {
            background: rgba(255, 255, 255, 0.05) !important;
            backdrop-filter: blur(20px) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 12px !important;
            color: rgba(255, 255, 255, 0.9) !important;
        }
        
        /* Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: rgba(0, 0, 0, 0.2);
        }
        
        ::-webkit-scrollbar-thumb {
            background: rgba(255, 255, 255, 0.15);
            border-radius: 10px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: rgba(255, 255, 255, 0.25);
        }

        /* Audio player styling */
        audio {
            width: 100%;
            margin: 1rem 0;
            filter: invert(1) hue-rotate(180deg);
        }

        /* FIXED: Voice recorder button positioning - BESIDE TEXT BOX */
        [data-testid="stVerticalBlock"]:has(> div > .stColumn > div > div > audio-recorder) {
            position: fixed !important;
            bottom: 16px !important;
            right: calc(50% - 470px) !important;
            z-index: 1001 !important;
            width: 50px !important;
            height: 50px !important;
        }

        audio-recorder {
            display: block !important;
            width: 50px !important;
            height: 50px !important;
            background: rgba(255, 255, 255, 0.1) !important;
            backdrop-filter: blur(20px) !important;
            border: 2px solid rgba(255, 255, 255, 0.2) !important;
            border-radius: 50% !important;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4) !important;
            transition: all 0.3s ease !important;
            cursor: pointer !important;
        }

        audio-recorder:hover {
            background: rgba(255, 255, 255, 0.15) !important;
            border-color: rgba(255, 255, 255, 0.3) !important;
            transform: scale(1.05) !important;
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.5) !important;
        }

        .stColumn:has(audio-recorder) {
            position: fixed !important;
            bottom: 16px !important;
            right: calc(50% - 470px) !important;
            width: 50px !important;
            height: 50px !important;
            z-index: 1001 !important;
            padding: 0 !important;
            margin: 0 !important;
        }

        div:has(> audio-recorder) {
            position: fixed !important;
            bottom: 16px !important;
            right: calc(50% - 470px) !important;
            width: 50px !important;
            height: 50px !important;
            z-index: 1001 !important;
        }
        </style>
    """, unsafe_allow_html=True)

# --- HELPER FUNCTIONS ---
def transcribe_audio(audio_bytes, language_code="en"):
    """Convert audio to text using Google Speech Recognition with language support"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_file_path = tmp_file.name
        
        try:
            audio = AudioSegment.from_file(tmp_file_path)
            wav_path = tmp_file_path.replace('.wav', '_converted.wav')
            audio.export(wav_path, format="wav")
            audio_file_path = wav_path
        except:
            audio_file_path = tmp_file_path
        
        recognizer = sr.Recognizer()
        with sr.AudioFile(audio_file_path) as source:
            audio_data = recognizer.record(source)
            # Use language code for recognition
            text = recognizer.recognize_google(audio_data, language=language_code)
        
        os.unlink(tmp_file_path)
        if audio_file_path != tmp_file_path:
            os.unlink(audio_file_path)
        
        return text
    except sr.UnknownValueError:
        st.error("Could not understand audio. Please speak clearly.")
        return None
    except sr.RequestError as e:
        st.error(f"Could not request results; {e}")
        return None
    except Exception as e:
        st.error(f"Transcription error: {e}")
        return None

def text_to_speech(text, language_code="en"):
    """Convert text to speech using gTTS with language support"""
    try:
        tts = gTTS(text=text, lang=language_code, slow=False)
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
            tts.save(tmp_file.name)
            tmp_file_path = tmp_file.name
        
        with open(tmp_file_path, 'rb') as f:
            audio_bytes = f.read()
        
        os.unlink(tmp_file_path)
        
        return audio_bytes
    except Exception as e:
        st.error(f"TTS error: {e}")
        return None

def autoplay_audio(audio_bytes):
    """Auto-play audio in the browser"""
    b64 = base64.b64encode(audio_bytes).decode()
    audio_html = f"""
        <audio autoplay>
            <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
        </audio>
    """
    st.markdown(audio_html, unsafe_allow_html=True)

def get_conversation_context():
    """Build conversation context from chat history for follow-up questions"""
    context = ""
    # Get last 3 exchanges for context
    recent_messages = st.session_state.messages[-6:] if len(st.session_state.messages) > 6 else st.session_state.messages
    
    for msg in recent_messages:
        role = "User" if msg["role"] == "user" else "Assistant"
        context += f"{role}: {msg['content']}\n"
    
    return context

def get_story_and_prompt(query: str, model_name: str, language_code: str, conversation_context: str = ""):
    """Send query to FastAPI backend with language and context"""
    try:
        payload = {
            "query": query,
            "model_name": model_name,
            "language": language_code,
            "context": conversation_context
        }
        
        response = requests.post(FASTAPI_URL, json=payload)
        response.raise_for_status()
        data = response.json()
        return data.get("funny_answer"), data.get("image_prompt")
    except requests.exceptions.RequestException as e:
        st.error(f"Connection error: {e}")
        return "Unable to connect to the storyteller service.", "a broken connection"
    except Exception as e:
        st.error(f"An unexpected error occurred: {e}")
        return "Something went wrong.", "an error screen"

def generate_image(prompt: str):
    if not HF_API_KEY:
        st.error("Hugging Face API Key not found.")
        return None

    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    payload = {"inputs": prompt}
    retries = 3
    wait_time = 10

    for i in range(retries):
        try:
            response = requests.post(IMAGE_API_URL, headers=headers, json=payload, timeout=60)
            if response.status_code == 503:
                estimated_time = response.json().get('estimated_time', wait_time)
                st.info(f"Model loading, waiting {int(estimated_time)} seconds...")
                time.sleep(estimated_time)
                continue
            response.raise_for_status()
            return response.content
        except requests.exceptions.Timeout:
            st.warning(f"Timeout. Retrying ({i+1}/{retries})...")
            time.sleep(wait_time)
        except requests.exceptions.RequestException as e:
            st.error(f"Image API Error: {e}")
            return None
        except Exception as e:
            st.error(f"Unexpected error: {e}")
            return None
    st.error("Image generation failed after retries.")
    return None

# --- MAIN APP ---
st.set_page_config(
    layout="wide",
    page_title="StoryTime",
    page_icon="✦"
)

load_css()

st.title("StoryTime")
st.markdown('<p class="subtitle">AI-POWERED MULTILINGUAL STORYTELLING WITH VOICE</p>', unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_language" not in st.session_state:
    st.session_state.selected_language = "English"

# Settings in two columns
col_model, col_lang = st.columns(2)

with col_model:
    selected_model = st.selectbox(
        "Choose your storyteller",
        ("llama3", "mistral", "qwen", "mistralq4"),
        index=0
    )

with col_lang:
    selected_language = st.selectbox(
        "Choose language",
        list(LANGUAGES.keys()),
        index=0
    )
    st.session_state.selected_language = selected_language

language_code = LANGUAGES[selected_language]["code"]

# Create column layout for voice button
col1, col2 = st.columns([0.95, 0.05])

with col2:
    audio_bytes = audio_recorder(
        text="",
        recording_color="#ff4444",
        neutral_color="#666666",
        icon_size="2x",
        key="voice_input"
    )

# Process voice input
if audio_bytes and audio_bytes != st.session_state.get("last_audio"):
    st.session_state.last_audio = audio_bytes
    
    with st.spinner("🎤 Transcribing..."):
        transcribed_text = transcribe_audio(audio_bytes, language_code)
    
    if transcribed_text:
        st.session_state.voice_query = transcribed_text
        st.rerun()

# Display messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "image" in message and message["image"] is not None:
            st.image(message["image"], caption=message.get('caption', ''))
        if "audio" in message and message["audio"] is not None:
            st.audio(message["audio"], format="audio/mp3")

# Handle voice query
if "voice_query" in st.session_state:
    prompt = st.session_state.voice_query
    del st.session_state.voice_query
else:
    prompt = st.chat_input("what story should we tell?")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        
        # Get conversation context for follow-up questions
        conversation_context = get_conversation_context()
        
        with st.spinner("crafting your story..."):
            funny_answer, image_prompt = get_story_and_prompt(
                prompt, 
                selected_model, 
                language_code,
                conversation_context
            )

        if funny_answer:
            message_placeholder.markdown(funny_answer + "\n\n*creating visuals and audio...*")
        else:
            message_placeholder.markdown("Failed to generate story.")
            st.session_state.messages.append({"role": "assistant", "content": "Failed to generate story."})
            st.stop()

        # Generate image
        image_bytes = None
        if image_prompt:
            with st.spinner("generating image..."):
                image_bytes = generate_image(image_prompt)

        # Generate speech in selected language
        audio_content = None
        with st.spinner("generating speech..."):
            audio_content = text_to_speech(funny_answer, language_code)

        # Display everything
        message_placeholder.markdown(funny_answer)
        
        if image_bytes:
            st.image(image_bytes, caption=image_prompt)
        
        if audio_content:
            st.audio(audio_content, format="audio/mp3")
            autoplay_audio(audio_content)

    assistant_message = {"role": "assistant", "content": funny_answer}
    if image_bytes:
        assistant_message["image"] = image_bytes
        assistant_message["caption"] = image_prompt
    if audio_content:
        assistant_message["audio"] = audio_content
    st.session_state.messages.append(assistant_message)
    st.rerun()