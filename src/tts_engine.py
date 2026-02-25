"""
Vietnamese Text-to-Speech engine using Tacotron2
"""

import torch
import numpy as np
from typing import Optional
import logging
import tempfile
import os

logger = logging.getLogger(__name__)


class TTSEngine:
    """Vietnamese TTS engine using Tacotron2"""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        vocoder_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize TTS engine
        
        Args:
            model_path: Path to Tacotron2 model
            vocoder_path: Path to vocoder model
            device: Device to run on
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading TTS model on {self.device}")
        
        # Load Tacotron2 model
        if model_path and os.path.exists(model_path):
            self.tacotron2 = torch.load(model_path, map_location=self.device)
        else:
            # Use pretrained Tacotron2 as fallback
            logger.warning("Model path not found, using pretrained model")
            from torch.hub import load
            self.tacotron2 = load(
                'nvidia/DeepLearningExamples:torchhub',
                'nvidia_tacotron2',
                pretrained=True,
                model_math='fp32'
            )
        
        self.tacotron2 = self.tacotron2.to(self.device)
        self.tacotron2.eval()
        
        # Load vocoder (WaveGlow)
        if vocoder_path and os.path.exists(vocoder_path):
            self.vocoder = torch.load(vocoder_path, map_location=self.device)
        else:
            logger.warning("Vocoder path not found, using pretrained vocoder")
            from torch.hub import load
            self.vocoder = load(
                'nvidia/DeepLearningExamples:torchhub',
                'nvidia_waveglow',
                pretrained=True,
                model_math='fp32'
            )
        
        self.vocoder = self.vocoder.to(self.device)
        self.vocoder.eval()
        
        logger.info("TTS engine initialized")
    
    def synthesize(self, text: str, output_path: Optional[str] = None) -> bytes:
        """
        Synthesize speech from text
        
        Args:
            text: Input text in Vietnamese
            output_path: Optional path to save audio file
            
        Returns:
            Audio bytes (WAV format)
        """
        try:
            # Preprocess text (Vietnamese text normalization)
            processed_text = self._preprocess_text(text)
            
            # Tokenize
            sequence = self._text_to_sequence(processed_text)
            sequence = torch.IntTensor(sequence).unsqueeze(0).to(self.device)
            
            # Generate mel spectrogram
            with torch.no_grad():
                mel_outputs, mel_outputs_postnet, _, alignments = self.tacotron2.inference(sequence)
            
            # Generate audio with vocoder
            with torch.no_grad():
                audio = self.vocoder.infer(mel_outputs_postnet)
            
            # Convert to numpy and normalize
            audio_numpy = audio[0].data.cpu().numpy()
            audio_numpy = audio_numpy / np.abs(audio_numpy).max()
            audio_numpy = (audio_numpy * 32767).astype(np.int16)
            
            # Convert to WAV bytes
            import wave
            import io
            
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, 'wb') as wav_file:
                wav_file.setnchannels(1)  # Mono
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(22050)  # Sample rate
                wav_file.writeframes(audio_numpy.tobytes())
            
            audio_bytes = wav_buffer.getvalue()
            
            # Save to file if path provided
            if output_path:
                with open(output_path, 'wb') as f:
                    f.write(audio_bytes)
            
            return audio_bytes
            
        except Exception as e:
            logger.error(f"TTS synthesis error: {e}")
            raise
    
    def _preprocess_text(self, text: str) -> str:
        """Preprocess Vietnamese text"""
        # Basic text normalization
        text = text.strip()
        # Add more Vietnamese-specific preprocessing here
        return text
    
    def _text_to_sequence(self, text: str) -> list:
        """Convert text to sequence (simplified)"""
        # This is a simplified version
        # In production, use proper Vietnamese text-to-sequence
        char_to_id = {chr(i): i for i in range(256)}
        sequence = [char_to_id.get(c, 0) for c in text]
        return sequence
