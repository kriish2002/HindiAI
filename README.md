# Hindi AI Voice Assistant 🎙️🇮🇳

A fast, local Hindi & Hinglish voice assistant running on your Windows PC using:
- **Ollama (`qwen2.5:1.5b`)**: Local LLM intelligence for conversational Hindi / Hinglish.
- **Faster-Whisper (`base` int8 CPU)**: Real-time speech-to-text with auto-silence detection.
- **Piper TTS (`hi_IN-priyamvada-medium`)**: High-speed, natural offline neural Hindi voice synthesis.

## Requirements
- Python 3.10+
- [Ollama](https://ollama.com/) with `qwen2.5:1.5b` (`ollama run qwen2.5:1.5b`)
- Working microphone and audio output

## Setup
1. Clone this repository:
   ```bash
   git clone https://github.com/kriish2002/HindiAI.git
   cd HindiAI
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the assistant:
   ```bash
   python assistant.py
   ```
