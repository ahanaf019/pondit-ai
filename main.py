import os
import librosa
import torch
import numpy as np
import gradio as gr
from typing import Optional, List, Tuple
from transformers import (
    WhisperTokenizer,
    WhisperProcessor,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    SpeechT5Processor,
    SpeechT5ForTextToSpeech,
    SpeechT5HifiGan,
    # --- New import for the embedding generator ---
    AutoModel,
)

import requests
import json
import soundfile as sf
# --- New import for loading the audio file ---
import io
# ============================================================
# 1. SHARED DEVICE CONFIGURATION
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {device}")




# ============================================================
# 2. MODEL INITIALIZATION (ASR - Speech-to-Text)
# ============================================================
asr_model_path = "bangla-speech-processing/BanglaASR"
print("🔄 Loading Whisper ASR model...")
feature_extractor = WhisperFeatureExtractor.from_pretrained(asr_model_path)
tokenizer = WhisperTokenizer.from_pretrained(asr_model_path)
processor = WhisperProcessor.from_pretrained(asr_model_path)
model = WhisperForConditionalGeneration.from_pretrained(asr_model_path).to(device)
print("✅ Whisper ASR model loaded successfully!")

# ============================================================
# 3. MODEL INITIALIZATION (TTS - Text-to-Speech)
# ============================================================
print("🔄 Loading high-quality TTS models...")
tts_processor = SpeechT5Processor.from_pretrained("microsoft/speecht5_tts")
tts_model = SpeechT5ForTextToSpeech.from_pretrained("microsoft/speecht5_tts").to(device)
vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device)
print("✅ High-quality TTS models loaded.")

# ============================================================
# 4. N8N WORKFLOW INTEGRATION
# ============================================================
def trigger_n8n_workflow(transcribed_text: str) -> str:
    # IMPORTANT: Replace this with your actual n8n production webhook URL
    # webhook_url = "http://localhost:5678/webhook/758d4454-badb-449f-8b1d-d3f9f44f45fd"
    webhook_url = "http://localhost:5678/webhook-test/758d4454-badb-449f-8b1d-d3f9f44f45fd"
    headers = {"Content-Type": "application/json"}
    payload = {"transcription": transcribed_text}
    try:
        response = requests.post(webhook_url, data=json.dumps(payload), headers=headers)
        response.raise_for_status()
        n8n_data = response.json()
        print(f"✅ Received response from n8n: {n8n_data}")
        if isinstance(n8n_data, list) and n8n_data:
            bot_response = n8n_data[0].get('output', "Error: 'output' key not found.")
        elif isinstance(n8n_data, dict):
            bot_response = n8n_data.get('output', "Error: 'output' key not found.")
        else:
            bot_response = "Error: Unexpected format from n8n."
        return bot_response
    except requests.exceptions.RequestException as e:
        print(f"❌ Error communicating with n8n: {e}")
        return "Sorry, I couldn't connect to my brain."
    except json.JSONDecodeError:
        print(f"❌ Error decoding JSON response from n8n: {response.text}")
        return "Sorry, I received an invalid response."




# ============================================================
# 6. AUDIO-TO-TEXT TRANSCRIPTION (ASR)
# ============================================================
def transcribe_audio(audio_input: Tuple[int, np.ndarray]) -> str:
    if audio_input is None: return "No audio detected."
    sr, audio_array = audio_input
    if audio_array is None or len(audio_array) == 0: return "No audio detected."
    print(f"\n🎧 Received audio: shape={audio_array.shape}, dtype={audio_array.dtype}, sample_rate={sr}")
    if audio_array.ndim > 1: audio_array = np.mean(audio_array, axis=1)
    if not np.issubdtype(audio_array.dtype, np.floating): audio_array = audio_array.astype(np.float32) / (np.abs(audio_array).max() or 1.0)
    if sr != 16000: audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=16000)
    input_features = feature_extractor(audio_array, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    with torch.no_grad():
        predicted_ids = model.generate(inputs=input_features)[0]
    transcription = processor.decode(predicted_ids, skip_special_tokens=True)
    print(f"🗣️ Transcribed text: {transcription}")
    return transcription


# ============================================================
# 7. MAIN CHAT LOGIC
# ============================================================
def process_user_message(message, image, audio, chat_history, state_data):
    user_msg, bot_reply, tts_output = "", "", None
    if message:
        user_msg = message
        bot_reply = trigger_n8n_workflow(user_msg)
    elif audio is not None:
        transcription = transcribe_audio(audio)
        if transcription and transcription != "No audio detected.":
            user_msg = f"[🎤 Audio transcription] {transcription}"
            bot_reply = trigger_n8n_workflow(transcription)
        else:
            user_msg = "[🎤 No audio detected]"
            bot_reply = "I couldn't hear anything, please try again."
    elif image is not None:
        user_msg = "[🖼️ Image uploaded]"
        bot_reply = "Sorry, I can't process images yet."
    else:
        user_msg = "[❓ No input detected]"
        bot_reply = "Please type a message or record your voice."
    chat_history.append({"role": "user", "content": user_msg})
    chat_history.append({"role": "assistant", "content": bot_reply})
    state_data["last_input"] = user_msg
    state_data["last_output"] = bot_reply
    return chat_history, state_data, tts_output


# ============================================================
# 8. GRADIO USER INTERFACE
# ============================================================
def create_interface():
    # ... (CSS remains the same)
    with gr.Blocks(title="Advanced Multimodal Chatbot") as demo:
        # ... (UI components remain the same)
        gr.Markdown("# 🤖 Advanced Multimodal Chatbot...")
        # ... the rest of the UI code is identical
        chat_state = gr.State({"last_input": "", "last_output": ""})
        chat_history_state = gr.State([])
        with gr.Row():
            with gr.Column(scale=4, elem_classes="wrap-chat"):
                chatbot_display = gr.Chatbot(label="Conversation", height=600, type="messages")
                with gr.Group(elem_classes="input-tabs"):
                    with gr.Tabs():
                        with gr.TabItem("💬 Text Chat"):
                            user_text = gr.Textbox(placeholder="Type your message and press Enter...", show_label=False, lines=3)
                        with gr.TabItem("🎙️ Voice Chat"):
                            audio_input = gr.Audio(sources=["microphone"], type="numpy", label="Record your message and click Send")
                        with gr.TabItem("🖼️ Image Chat"):
                            image_input = gr.Image(label="Upload an image", type="numpy")
                    with gr.Row(elem_classes="send-clear-row"):
                        send_btn = gr.Button("Send", variant="primary")
                        clear_btn = gr.Button("Clear Chat", variant="secondary")
        inputs = [user_text, image_input, audio_input, chat_history_state, chat_state]
        outputs = [chatbot_display, chat_state]
        send_btn.click(fn=process_user_message, inputs=inputs, outputs=outputs)
        user_text.submit(fn=process_user_message, inputs=inputs, outputs=outputs)
        def clear_all(): return [], {"last_input": "", "last_output": ""}, None
        clear_btn.click(fn=clear_all, outputs=outputs)
    return demo


# ============================================================
# 9. MAIN ENTRY POINT
# ============================================================
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(share=False, debug=True)