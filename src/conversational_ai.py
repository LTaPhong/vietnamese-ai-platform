"""
Main Conversational AI pipeline: Speech → LLM → Speech
"""

import logging
from typing import Optional
from .speech_processor import SpeechProcessor
from .llm_inference import LLMInference
from .tts_engine import TTSEngine

logger = logging.getLogger(__name__)


class ConversationalAI:
    """End-to-end conversational AI system"""
    
    def __init__(
        self,
        stt_model: str = "phowhisper",
        llm_model: str = "meta-llama/Llama-2-7b-chat-hf",
        tts_model_path: Optional[str] = None,
        use_quantization: bool = True,
        device: Optional[str] = None
    ):
        """
        Initialize conversational AI system
        
        Args:
            stt_model: STT model name
            llm_model: LLM model name
            tts_model_path: Path to TTS model
            use_quantization: Use LLM quantization
            device: Device to run on
        """
        logger.info("Initializing Conversational AI system...")
        
        self.speech_processor = SpeechProcessor(model_name=stt_model, device=device)
        self.llm = LLMInference(
            model_name=llm_model,
            use_quantization=use_quantization,
            device=device
        )
        self.tts = TTSEngine(model_path=tts_model_path, device=device)
        
        self.conversation_history = []
        logger.info("Conversational AI system initialized")
    
    def speech_to_speech(
        self,
        audio_path: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        system_prompt: Optional[str] = None
    ) -> bytes:
        """
        Complete speech-to-speech pipeline
        
        Args:
            audio_path: Path to input audio file
            audio_bytes: Audio file bytes
            system_prompt: Optional system prompt for conversation
            
        Returns:
            Output audio bytes
        """
        # Step 1: Speech-to-Text
        if audio_path:
            user_text = self.speech_processor.transcribe(audio_path)
        elif audio_bytes:
            user_text = self.speech_processor.transcribe_bytes(audio_bytes)
        else:
            raise ValueError("Either audio_path or audio_bytes must be provided")
        
        logger.info(f"Transcribed: {user_text}")
        
        # Step 2: LLM Generation
        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": user_text})
        
        # Generate response
        assistant_text = self.llm.chat(
            self.conversation_history,
            system_prompt=system_prompt or "You are a helpful Vietnamese assistant."
        )
        
        logger.info(f"Generated: {assistant_text}")
        
        # Add to history
        self.conversation_history.append({"role": "assistant", "content": assistant_text})
        
        # Step 3: Text-to-Speech
        audio_output = self.tts.synthesize(assistant_text)
        
        return audio_output
    
    def reset_conversation(self):
        """Reset conversation history"""
        self.conversation_history = []
        logger.info("Conversation history reset")
