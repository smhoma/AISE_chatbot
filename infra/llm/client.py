# ai_engine/infra/llm/client.py
from openai import OpenAI
import base64
from contextlib import contextmanager
import mimetypes
import os
from tempfile import NamedTemporaryFile
import time
from pydub import AudioSegment
from core.config import settings


class ModelTimeoutError(Exception):
    pass

class BaseLLMClient:
    """Abstract base class for all LLM clients."""
    def predict(self, prompt: str) -> str:
        raise NotImplementedError
    
    def transcribe(self, audio_file) -> str:
        raise NotImplementedError

    @contextmanager
    def ensure_mp3_input(self, audio_file: str):
        """
        Yield an MP3 file path. If input is not mp3, convert it to a temporary mp3.
        """
        if not audio_file:
            raise ModelTimeoutError("No audio file was provided")
        if not os.path.exists(audio_file):
            raise ModelTimeoutError("The provided audio file path does not exist")

        ext = os.path.splitext(audio_file)[1].lower()
        if ext == ".mp3":
            yield audio_file
            return

        temp_mp3_path = None
        try:
            audio = AudioSegment.from_file(audio_file)
            with NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                temp_mp3_path = tmp.name

            audio.export(temp_mp3_path, format="mp3", bitrate="192k")
            yield temp_mp3_path
        except Exception as e:
            raise ModelTimeoutError(f"Audio conversion to mp3 failed: {e}") from e
        finally:
            if temp_mp3_path and os.path.exists(temp_mp3_path):
                try:
                    os.remove(temp_mp3_path)
                except OSError:
                    pass

class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key=None, base_url=None, model_name=None):
        self.client = OpenAI(
            api_key=api_key or settings.API_KEY,
            base_url=base_url or settings.BASE_URL,
        )
        self.model_name = model_name or settings.MODEL_NAME

    def predict(self, prompt: str, retries=3, delay=2) -> str:
        """Send prompt to OpenAI and handle errors/retries."""
        for attempt in range(1, retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                print(f"[OpenAIClient] Attempt {attempt} failed: {e}")
                if attempt == retries:
                    raise ModelTimeoutError("OpenAI request failed after retries")
                time.sleep(delay)

    def transcribe(self, audio_file, model="whisper-1", retries=3, delay=2) -> str:
        """Transcribe audio using OpenAI's Whisper model."""
        with self.ensure_mp3_input(audio_file) as prepared_audio_file:
            file_name = os.path.basename(prepared_audio_file) or "audio.mp3"
            mime_type = mimetypes.guess_type(file_name)[0] or "audio/mpeg"

            with open(prepared_audio_file, "rb") as f:
                audio_bytes = f.read()

            if not audio_bytes:
                raise ModelTimeoutError("The uploaded audio file is empty")

            last_error = None
            for attempt in range(1, retries + 1):
                try:
                    response = self.client.audio.transcriptions.create(
                        file=(file_name, audio_bytes, mime_type),
                        model=model
                    )
                    return response.text.strip()
                except Exception as e:
                    last_error = e
                    print(f"[OpenAIClient] Transcription failed: {e}")
                    if attempt == retries:
                        raise ModelTimeoutError(f"OpenAI transcription failed: {last_error}")
                    time.sleep(delay)


class GeminiClient(OpenAIClient):
    """Client for Gemini models that handles audio transcription via chat.completions."""

    @staticmethod
    def _extract_text_content(content) -> str:
        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str) and text.strip():
                        text_parts.append(text.strip())
            return "\n".join(text_parts).strip()

        return ""

    def transcribe(self, audio_file, model="gemini-3.1-pro-preview", retries=3, delay=2) -> str:
        with self.ensure_mp3_input(audio_file) as prepared_audio_file:
            file_name = os.path.basename(prepared_audio_file) or "audio.mp3"
            mime_type = mimetypes.guess_type(file_name)[0] or "audio/mpeg"

            with open(prepared_audio_file, "rb") as f:
                audio_bytes = f.read()

            if not audio_bytes:
                raise ModelTimeoutError("The uploaded audio file is empty")

            audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")
            file_data = f"data:{mime_type};base64,{audio_b64}"

            last_error = None
            for attempt in range(1, retries + 1):
                try:
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=[
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": (
                                            "Transcribe this audio accurately. "
                                            "Return only the transcription text."
                                            "Audio Language: Persian."
                                        ),
                                    },
                                    {
                                        "type": "file",
                                        "file": {
                                            "file_data": file_data,
                                        },
                                    },
                                ],
                            }
                        ],
                        temperature=0,
                    )

                    content = response.choices[0].message.content
                    text = self._extract_text_content(content)
                    if text:
                        return text
                    raise ModelTimeoutError("Gemini transcription returned an empty response")
                except Exception as e:
                    last_error = e
                    print(f"[GeminiClient] Transcription failed: {e}")
                    if attempt == retries:
                        raise ModelTimeoutError(f"Gemini transcription failed: {last_error}")
                    time.sleep(delay)
