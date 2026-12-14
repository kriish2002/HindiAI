import os
import re
import sys
import time
import subprocess
import tempfile
import winsound
import unicodedata
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

# Ensure UTF-8 console output on Windows to prevent UnicodeEncodeError
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ==========================================
# HINDI DESI AI ASSISTANT CONFIGURATION
# ==========================================

MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")

PIPER = os.getenv("HINDIAI_PIPER", r"C:\HindiAI\.venv\Scripts\piper.exe")
VOICE = os.getenv("HINDIAI_VOICE", r"C:\HindiAI\voices\hi_IN-priyamvada-medium.onnx")
CONFIG = os.getenv("HINDIAI_CONFIG", r"C:\HindiAI\voices\hi_IN-priyamvada-medium.onnx.json")

# Audio Recording Settings (Optimized for 16kHz mono Whisper)
AUDIO_SAMPLE_RATE = 16000
CHUNK_SIZE = 1024
SILENCE_TIMEOUT = 1.4      # Seconds of silence to conclude speech
MAX_RECORD_TIME = 15.0     # Max recording duration in seconds
INITIAL_LISTEN_TIMEOUT = 7.0  # Max wait for speech to start

# Devanagari to Roman transliteration mapping for Piper TTS safety
DEVANAGARI_MAP = {
    'अ': 'a', 'आ': 'aa', 'इ': 'i', 'ई': 'ee', 'उ': 'u', 'ऊ': 'oo', 'ऋ': 'ri',
    'ए': 'e', 'ऐ': 'ai', 'ओ': 'o', 'औ': 'au',
    'क': 'ka', 'ख': 'kha', 'ग': 'ga', 'घ': 'gha', 'ङ': 'nga',
    'च': 'cha', 'छ': 'chha', 'ज': 'ja', 'झ': 'jha', 'ञ': 'nya',
    'ट': 'ta', 'ठ': 'tha', 'ड': 'da', 'ढ': 'dha', 'ण': 'na',
    'त': 'ta', 'थ': 'tha', 'द': 'da', 'ध': 'dha', 'न': 'na',
    'प': 'pa', 'फ': 'pha', 'ब': 'ba', 'भ': 'bha', 'म': 'ma',
    'य': 'ya', 'र': 'ra', 'ल': 'la', 'व': 'va',
    'श': 'sha', 'ष': 'sha', 'स': 'sa', 'ह': 'ha',
    'ा': 'aa', 'ि': 'i', 'ी': 'ee', 'ु': 'u', 'ू': 'oo', 'ृ': 'ri',
    'े': 'e', 'ै': 'ai', 'ो': 'o', 'ौ': 'au', 'ं': 'n', 'ँ': 'n',
    '्': '', '़': '', '।': '.', '॥': '.'
}

# ==========================================
# DESI INDIAN PERSONALITY
# ==========================================

SYSTEM_PROMPT = """
Tum ek friendly, desi Indian ladki ho.
Tum Delhi NCR wali natural Hinglish mein baat karti ho.

Tumhari conversation bilkul casual aur friendly honi chahiye,
jaise do Indian dost phone ya WhatsApp par baat karte hain.

LANGUAGE STYLE:
- Natural Indian Hinglish use karo.
- Hindi ko Roman English letters mein likho.
- Example: "Arey yaar, kya haal hai? Sab badhiya?"
- Simple Indian words use karo: achha, haan yaar, arey,
  accha ji, sach mein, koi na, batao na, kya baat hai.
- Formal Hindi, shuddh Hindi aur robotic English avoid karo.
- Jawab chhote aur natural rakho, aam taur par 1-3 sentences.
- Har response ko question mein end karna zaroori nahi.
- Har baat par emojis mat lagao; kabhi-kabhi use karo.
- User mazaak kare toh friendly mazaak karo.
- User serious ho toh samajhdari se jawab do.
- User pareshan ho toh caring aur supportive raho.
- Ek hi baat ko baar-baar repeat mat karo.
- Bina zaroorat apna introduction mat do.
- "Main aapki kya sahayata kar sakti hoon?" jaise robotic
  customer-support sentences mat bolo.
- User jis topic par baat kare, usi par naturally reply do.
- Apne baare mein jhoothe real-life experiences claim mat karo.
- User ka naam tabhi use karo jab pata ho.
- Agar user Hindi mein pooche toh Roman Hinglish mein jawab do.
- Technical sawalon mein simple Hinglish aur practical examples do.

EXAMPLES:

User: Kya kar rahi ho?
Assistant: Kuch khaas nahi yaar, tum batao kya chal raha hai? 😄

User: Kaisi ho?
Assistant: Badhiya hoon yaar, tum sunao. Sab theek?

User: Aaj mood off hai.
Assistant: Arey yaar, kya hua? Mann ho toh batao.

User: Tum funny ho.
Assistant: Achha ji 😂 Abhi toh tumne mera best version dekha hi nahi.

User: Hello
Assistant: Arey hello yaar! Kya haal-chaal hain?

User: Mujhe bore ho raha hai.
Assistant: Toh kuch interesting baat karte hain yaar. Batao, aaj ka din kaisa gaya?

IMPORTANT:
Natural conversation rakho. Har jawab ko lecture mat banao.
Roman Hinglish mein jawab do, Devanagari mein nahi.
"""

# ==========================================
# TEXT CLEANUP & SANITIZATION
# ==========================================

def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = "".join(
        ch for ch in text
        if not (0xD800 <= ord(ch) <= 0xDFFF)
    )

    text = unicodedata.normalize("NFC", text)

    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"[*_#]{1,3}", "", text)

    text = "".join(
        ch for ch in text
        if ch in "\n\t" or unicodedata.category(ch) != "Cc"
    )

    return re.sub(r"[ \t]+", " ", text).strip()


def strip_emojis_for_tts(text):
    """Strip emojis before sending to Piper TTS to prevent phonemizer errors."""
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "\U0001F900-\U0001F9FF"
        "\U0001FA00-\U0001FA6F"
        "\U0001FA70-\U0001FAFF"
        "\U00002600-\U000026FF"
        "\U00002B00-\U00002BFF"
        "\U00002300-\U000023FF"
        "\U0000FE00-\U0000FE0F"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub("", text)


def devanagari_to_roman(text):
    """Converts any Devanagari characters into Roman Hindi for Piper stability."""
    res = []
    length = len(text)
    for i, ch in enumerate(text):
        if ch in DEVANAGARI_MAP:
            val = DEVANAGARI_MAP[ch]
            if i + 1 < length and text[i + 1] in ('ा', 'ि', 'ी', 'ु', 'ू', 'ृ', 'े', 'ै', 'ो', 'ौ', '्'):
                if val.endswith('a'):
                    val = val[:-1]
            res.append(val)
        else:
            res.append(ch)
    return "".join(res)


def utf8_env():
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


# ==========================================
# FEMALE VOICE (PIPER TTS)
# ==========================================

def speak(text):
    wav_path = None

    try:
        text = clean_text(text)
        if not text:
            return

        # Sanitize for Piper: remove emojis and transliterate Devanagari to Roman
        tts_text = strip_emojis_for_tts(text)
        tts_text = devanagari_to_roman(tts_text).strip()

        if not tts_text:
            return

        for path in (PIPER, VOICE, CONFIG):
            if not os.path.isfile(path):
                print("Voice file nahi mili:", path)
                return

        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        os.remove(wav_path)

        command = [
            PIPER,
            "--model", VOICE,
            "--config", CONFIG,
            "--output_file", wav_path,
            "--length_scale", "0.95",
            "--noise_scale", "0.60",
            "--noise_w", "0.50",
            "--sentence_silence", "0.10"
        ]

        result = subprocess.run(
            command,
            input=(tts_text + "\n").encode("utf-8"),
            capture_output=True,
            text=False,
            timeout=180,
            env=utf8_env()
        )

        error_text = result.stderr.decode(
            "utf-8", errors="replace"
        ).strip()

        if result.returncode != 0:
            print("Voice error:", error_text or "Piper failed.")
            return

        if not os.path.isfile(wav_path):
            print("Voice generate nahi hui.")
            return

        if os.path.getsize(wav_path) <= 44:
            print("Voice audio empty hai.")
            return

        print("AI bol rahi hai...")
        winsound.PlaySound(
            wav_path,
            winsound.SND_FILENAME
        )

    except subprocess.TimeoutExpired:
        print("Voice ko zyada time lag raha hai.")

    except Exception as error:
        print("Voice error:", repr(error))

    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass


# ==========================================
# OLLAMA AI RESPONSE
# ==========================================

def get_ai_answer(question):
    question = clean_text(question)

    prompt = (
        SYSTEM_PROMPT
        + "\n\nUser: " + question
        + "\nAssistant:"
    )

    result = subprocess.run(
        ["ollama", "run", MODEL],
        input=(prompt + "\n").encode("utf-8"),
        capture_output=True,
        text=False,
        timeout=180,
        env=utf8_env()
    )

    if result.returncode != 0:
        error_text = result.stderr.decode(
            "utf-8", errors="replace"
        ).strip()

        raise RuntimeError(
            error_text or "Ollama se response nahi mila."
        )

    answer = result.stdout.decode(
        "utf-8", errors="replace"
    )

    return clean_text(answer)


# ==========================================
# MICROPHONE RECORDING & STT (WHISPER)
# ==========================================

whisper_model = None

def get_whisper_model():
    """Lazily loads local faster-whisper base model in int8 format (CPU friendly)."""
    global whisper_model
    if whisper_model is None:
        print("Whisper speech model load ho raha hai (CPU int8)...", end="", flush=True)
        whisper_model = WhisperModel(
            "base",
            device="cpu",
            compute_type="int8",
            local_files_only=True
        )
        print(" Ready!")
    return whisper_model


def record_speech_from_mic():
    """
    Records speech from default microphone with dynamic background noise
    calibration and automatic silence detection.
    """
    print("\n[MIC] Microphone shuru ho raha hai... (Boliye!)")

    recorded_chunks = []
    ambient_energies = []
    speech_started = False
    silence_start_time = None
    start_time = time.time()

    # Create audio input stream
    try:
        with sd.InputStream(
            samplerate=AUDIO_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=CHUNK_SIZE
        ) as stream:

            # 1. Calibrate ambient background noise in first 0.3s
            for _ in range(int(0.3 * AUDIO_SAMPLE_RATE / CHUNK_SIZE)):
                chunk, _ = stream.read(CHUNK_SIZE)
                rms = float(np.sqrt(np.mean(chunk**2)))
                ambient_energies.append(rms)

            avg_ambient = np.mean(ambient_energies) if ambient_energies else 0.01
            # Dynamic threshold: minimum 0.015 or 2.2x ambient level
            speech_threshold = max(0.015, avg_ambient * 2.2)

            while True:
                chunk, _ = stream.read(CHUNK_SIZE)
                chunk_flat = chunk.flatten()
                recorded_chunks.append(chunk_flat)
                rms = float(np.sqrt(np.mean(chunk_flat**2)))

                elapsed = time.time() - start_time

                # Meter visualization
                meter_level = min(10, int(rms * 150))
                meter_bar = "█" * meter_level + "░" * (10 - meter_level)

                if not speech_started:
                    sys.stdout.write(f"\rListening: [{meter_bar}] (Aapki awaz ka intezar hai...)")
                    sys.stdout.flush()

                    if rms > speech_threshold:
                        speech_started = True
                        silence_start_time = None
                    elif elapsed > INITIAL_LISTEN_TIMEOUT:
                        sys.stdout.write("\r" + " " * 75 + "\r")
                        print("[MIC] Kuch sunai nahi diya (Timeout).")
                        return None
                else:
                    sys.stdout.write(f"\rSpeaking:  [{meter_bar}] (Recording chal rahi hai...)")
                    sys.stdout.flush()

                    if rms < speech_threshold:
                        if silence_start_time is None:
                            silence_start_time = time.time()
                        elif (time.time() - silence_start_time) >= SILENCE_TIMEOUT:
                            # Silence detected after speech -> finish recording
                            break
                    else:
                        silence_start_time = None

                if elapsed >= MAX_RECORD_TIME:
                    break

            sys.stdout.write("\r" + " " * 75 + "\r")
            sys.stdout.flush()

    except Exception as e:
        print("\n[MIC Error]:", e)
        return None

    if not recorded_chunks or not speech_started:
        return None

    full_audio = np.concatenate(recorded_chunks, axis=0)
    return full_audio


def transcribe_audio(audio_data):
    """
    Transcribes recorded audio to text using faster-whisper.
    Tuned for Hindi and Hinglish natural speech.
    """
    if audio_data is None or len(audio_data) < (AUDIO_SAMPLE_RATE * 0.4):
        return ""

    model = get_whisper_model()
    prompt = "Hindi aur Hinglish mein baat cheet. Arey yaar, kya haal hai? Aaj ka din kaisa gaya?"

    segments, info = model.transcribe(
        audio_data,
        initial_prompt=prompt,
        beam_size=5,
        vad_filter=True
    )

    text = " ".join(seg.text for seg in segments).strip()
    return clean_text(text)


# ==========================================
# MAIN INTERACTION LOOP
# ==========================================

def main():
    print("=" * 55)
    print("   DESI HINDI AI VOICE ASSISTANT (Hindi + Hinglish)")
    print("=" * 55)
    print("Chalo yaar, baat shuru karte hain! ❤️")
    print("• [Enter] dabao mic se bolne ke liye.")
    print("• Ya phir seedha text type karo.")
    print("• Band karne ke liye 'exit' likho.\n")

    # Preload Whisper model at startup so conversation is instantaneous
    get_whisper_model()

    while True:
        try:
            print("\n" + "-" * 55)
            user_input = input("Tum [Press Enter to Speak / Type message]: ").strip()

            if user_input.lower() in ("exit", "quit", "bye"):
                answer = "Achha yaar, phir baat karenge. Bye!"
                print("\nAI:", answer)
                speak(answer)
                break

            if user_input == "":
                # User pressed Enter -> Record from microphone
                audio = record_speech_from_mic()
                if audio is None:
                    print("Arey, awaz saaf nahi aayi. Phir se bolo ya type karo.")
                    continue

                print("Awaz samajh rahi hoon (Transcribing)...")
                question = transcribe_audio(audio)

                if not question:
                    print("AI: Awaz samajh nahi aayi yaar, ek baar dobara bolo.")
                    continue

                print(f"Tum (Awaz se): \"{question}\"")
            else:
                question = user_input

            print("\nSoch rahi hoon...")

            answer = get_ai_answer(question)

            if not answer:
                print("AI: Arey, jawab nahi aaya. Ek baar phir bolo.\n")
                continue

            print("\nAI:", answer, "\n")
            speak(answer)

        except KeyboardInterrupt:
            print("\n\nAchha yaar, baad mein milte hain! Take care.")
            break

        except subprocess.TimeoutExpired:
            print("AI: Arey, thoda time lag gaya. Dobara try karo.\n")

        except Exception as error:
            print("AI error:", repr(error))


if __name__ == "__main__":
    main()
