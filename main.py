import streamlit as st
from streamlit_mic_recorder import mic_recorder
from gtts import gTTS
import os
import datetime
import webbrowser
import pyjokes
import google.generativeai as genai
import io
import speech_recognition as sr
from PIL import Image
from pydub import AudioSegment

st.set_page_config(page_title="ASK MY AI", layout="wide")

API_KEY = "AIzaSyDHv5inXxZbhI2WAoPTRRf2mNkHoxtpQRw" 

try:
    genai.configure(api_key=API_KEY)
    
except (KeyError, Exception) as e:
    st.error(f"API Key configuration error: {e}. Please make sure you have a valid key.")
    st.stop()

generation_config = {
    "temperature": 0.7,
    "top_p": 1,
    "top_k": 1,
    "max_output_tokens": 2048,
}

model = genai.GenerativeModel(
    model_name="gemini-1.5-flash", 
    generation_config=generation_config,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "language" not in st.session_state:
    st.session_state.language = "en"
if "lang_code" not in st.session_state:
    st.session_state.lang_code = "en-IN"

def get_gemini_response(prompt, image=None):
    """Gets a response from the Gemini LLM, handling multimodal input."""
    try:
        if image:
            prompt_parts = [prompt, image]
            response = model.generate_content(prompt_parts)
        else:
            response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error getting response from Gemini: {e}"

def speak(text, lang='en'):
    """Converts text to speech and returns the audio data to play in Streamlit."""
    try:
        tts = gTTS(text=text, lang=lang, slow=False)
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        return fp
    except Exception as e:
        st.error(f"Error in text-to-speech: {e}")
        return None

def transcribe_audio(audio_bytes):
    """Transcribes audio bytes to text after converting to WAV format."""
    r = sr.Recognizer()
    try:
        audio_segment = AudioSegment.from_file(io.BytesIO(audio_bytes))
        wav_buffer = io.BytesIO()
        audio_segment.export(wav_buffer, format="wav")
        wav_buffer.seek(0)

        with sr.AudioFile(wav_buffer) as source:
            audio_data = r.record(source)
        text = r.recognize_google(audio_data, language=st.session_state.lang_code)
        return text
    except sr.UnknownValueError:
        return "Could not understand audio"
    except sr.RequestError as e:
        return f"Speech recognition error; {e}"
    except Exception as e:
        st.error(f"An error occurred during audio processing: {e}")
        return "Audio processing error"


st.title("🤖 ASK MY AI ANYTHING")
st.write("Interact with your AI assistant using text, voice, or images.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "audio" in message and message["audio"]:
            st.audio(message["audio"])
        if "image" in message and message["image"]:
            st.image(message["image"], width=200)

with st.sidebar:
    st.header("Controls")
    
    lang_option = st.radio("Select Language", ('English', 'Hindi'))
    if lang_option == 'English':
        st.session_state.language = "en"
        st.session_state.lang_code = "en-IN"
    else:
        st.session_state.language = "hi"
        st.session_state.lang_code = "hi-IN"

    st.divider()

    st.subheader("Voice Input")
    audio_bytes_data = mic_recorder(start_prompt="Start Listening", stop_prompt="Stop Listening", key='recorder')
    if audio_bytes_data:
        st.audio(audio_bytes_data['bytes'])
        transcribed_text = transcribe_audio(audio_bytes_data['bytes'])
        st.write(f"**You said:** {transcribed_text}")
        st.session_state.user_prompt = transcribed_text 
    
    st.divider()
    
    st.subheader("Image Input")
    uploaded_image = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])
    if uploaded_image:
        st.image(uploaded_image, caption="Uploaded Image")

prompt = st.chat_input("What can I help you with?") or st.session_state.get('user_prompt')

if prompt and prompt not in ["Could not understand audio", "Audio processing error"]:
    st.session_state.user_prompt = None 
    
    user_message = {"role": "user", "content": prompt}
    if uploaded_image:
        user_message["image"] = uploaded_image
    st.session_state.messages.append(user_message)
    
    with st.chat_message("user"):
        st.markdown(prompt)
        if uploaded_image:
            st.image(uploaded_image, width=200)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            image_to_process = Image.open(uploaded_image) if uploaded_image else None
            
            full_prompt = f"You are a helpful bilingual assistant. Respond naturally in {'English' if st.session_state.language == 'en' else 'Hindi'}. Query: '{prompt}'"
            
            response_text = get_gemini_response(full_prompt, image=image_to_process)
            st.markdown(response_text)
            
            audio_response = speak(response_text, lang=st.session_state.language)
            if audio_response:
                st.audio(audio_response)
            
            assistant_message = {"role": "assistant", "content": response_text, "audio": audio_response}
            st.session_state.messages.append(assistant_message)
