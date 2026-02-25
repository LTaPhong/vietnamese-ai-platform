"""
Speech-to-Text processor using PhoWhisper for Vietnamese
"""

import torch
import whisper
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class SpeechProcessor:
    """Vietnamese Speech-to-Text processor using PhoWhisper"""
    
    def __init__(self, model_name: str = "phowhisper", device: Optional[str] = None):
        """
        Initialize speech processor
        
        Args:
            model_name: Whisper model name (phowhisper for Vietnamese)
            device: Device to run on (cuda/cpu), auto-detect if None
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        
        logger.info(f"Loading {model_name} model on {self.device}")
        try:
            self.model = whisper.load_model(model_name, device=self.device)
        except Exception as e:
            logger.warning(f"Could not load {model_name}, falling back to base")
            self.model = whisper.load_model("base", device=self.device)
        
        logger.info("Speech processor initialized")
    
    def transcribe(self, audio_path: str, language: str = "vi") -> str:
        """
        Transcribe audio to text
        
        Args:
            audio_path: Path to audio file
            language: Language code (vi for Vietnamese)
            
        Returns:
            Transcribed text
        """
        try:
            result = self.model.transcribe(
                audio_path,
                language=language,
                task="transcribe"
            )
            return result["text"].strip()
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            raise
    
    def transcribe_bytes(self, audio_bytes: bytes, language: str = "vi") -> str:
        """
        Transcribe audio bytes to text
        
        Args:
            audio_bytes: Audio file bytes
            language: Language code (vi for Vietnamese)
            
        Returns:
            Transcribed text
        """
        import tempfile
        import os
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = tmp_file.name
        
        try:
            text = self.transcribe(tmp_path, language)
        finally:
            os.unlink(tmp_path)
        
        return text
