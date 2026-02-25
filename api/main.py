"""
FastAPI application for Conversational Vietnamese AI Platform
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
import logging
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.conversational_ai import ConversationalAI

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Conversational Vietnamese AI Platform",
    description="Speech-to-Speech AI system for Vietnamese",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize AI system
try:
    ai_system = ConversationalAI(
        use_quantization=True,
        device="cuda" if os.getenv("USE_GPU", "true").lower() == "true" else "cpu"
    )
    logger.info("AI system initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize AI system: {e}")
    ai_system = None


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "service": "Conversational Vietnamese AI Platform",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Health check"""
    return {"status": "healthy", "ai_system_loaded": ai_system is not None}


@app.post("/api/speech-to-speech")
async def speech_to_speech(audio: UploadFile = File(...)):
    """
    Speech-to-Speech endpoint
    
    Args:
        audio: Audio file (WAV, MP3, etc.)
        
    Returns:
        Audio file with AI response
    """
    if ai_system is None:
        raise HTTPException(status_code=503, detail="AI system not initialized")
    
    try:
        # Read audio bytes
        audio_bytes = await audio.read()
        
        # Process speech-to-speech
        output_audio = ai_system.speech_to_speech(audio_bytes=audio_bytes)
        
        # Return audio response
        return Response(
            content=output_audio,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=response.wav"
            }
        )
    except Exception as e:
        logger.error(f"Speech-to-speech error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """
    Speech-to-Text endpoint
    
    Args:
        audio: Audio file
        
    Returns:
        Transcribed text
    """
    if ai_system is None:
        raise HTTPException(status_code=503, detail="AI system not initialized")
    
    try:
        audio_bytes = await audio.read()
        text = ai_system.speech_processor.transcribe_bytes(audio_bytes)
        return {"text": text}
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/tts")
async def text_to_speech(text: str):
    """
    Text-to-Speech endpoint
    
    Args:
        text: Input text in Vietnamese
        
    Returns:
        Audio file
    """
    if ai_system is None:
        raise HTTPException(status_code=503, detail="AI system not initialized")
    
    try:
        audio_bytes = ai_system.tts.synthesize(text)
        return Response(
            content=audio_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": "attachment; filename=tts_output.wav"
            }
        )
    except Exception as e:
        logger.error(f"TTS error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat(message: str, reset: bool = False):
    """
    Chat endpoint (text-only)
    
    Args:
        message: User message
        reset: Reset conversation history
        
    Returns:
        AI response
    """
    if ai_system is None:
        raise HTTPException(status_code=503, detail="AI system not initialized")
    
    try:
        if reset:
            ai_system.reset_conversation()
        
        # Add user message
        ai_system.conversation_history.append({"role": "user", "content": message})
        
        # Generate response
        response = ai_system.llm.chat(ai_system.conversation_history)
        
        # Add assistant response
        ai_system.conversation_history.append({"role": "assistant", "content": response})
        
        return {"response": response}
    except Exception as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/reset")
async def reset_conversation():
    """Reset conversation history"""
    if ai_system is None:
        raise HTTPException(status_code=503, detail="AI system not initialized")
    
    ai_system.reset_conversation()
    return {"status": "conversation reset"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
