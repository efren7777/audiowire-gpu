#!/usr/bin/env python3
"""
Reliable TTS HTTP API - Enhanced for Stability
- Keeps model loaded in memory for performance
- Enhanced error recovery and health monitoring
- Circuit breaker pattern for stability
- Better memory management
"""

import os
import io
import re
import sys
import json
import time
import logging
import datetime as dt
import pytz
from pathlib import Path
from typing import Optional, List
import unicodedata
import zipfile
import tempfile
import asyncio
from contextlib import asynccontextmanager

import torch
import torchaudio as ta
from pydub import AudioSegment

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field

# ================== Configuration ==================
VOICES_DIR = Path(os.getenv("VOICES_DIR", "/home/efrench/prod/v2/voices_wav"))
OUT_DIR = Path(os.getenv("OUT_DIR", "/home/efrench/prod/v2/scratch/voice_output"))
PORT = int(os.getenv("PORT", "8000"))
DEFAULT_SR = 24000

# ================== Logging Setup ==================
LOG_DIR = Path("/home/efrench/log/voice_generator")
LOG_DIR.mkdir(parents=True, exist_ok=True)
central = pytz.timezone('US/Central')
LOG_FILE = LOG_DIR / f"{dt.datetime.now(central).strftime('%Y-%m-%d')}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("reliable_voice_generator")

# ================== TTS Model =================
try:
    from chatterbox.tts import ChatterboxTTS
    TTS_AVAILABLE = True
except ImportError:
    logger.error("ChatterboxTTS not available - voice generation will fail")
    TTS_AVAILABLE = False

# ================== Circuit Breaker ===============
class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5, timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
    
    def can_execute(self) -> bool:
        if self.state == "CLOSED":
            return True
        elif self.state == "OPEN":
            if time.time() - self.last_failure_time > self.timeout:
                self.state = "HALF_OPEN"
                return True
            return False
        else:  # HALF_OPEN
            return True
    
    def record_success(self):
        self.failure_count = 0
        if self.state != "CLOSED":
            logger.info("Circuit breaker reset - service healthy")
            self.state = "CLOSED"
        else:
            self.state = "CLOSED"
    
    def record_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
            logger.error(f"Circuit breaker OPEN - service degraded after {self.failure_count} failures")
        elif self.state == "HALF_OPEN":
            self.state = "OPEN"
            logger.warning("Circuit breaker back to OPEN - service still unhealthy")

# ================== Reliable TTS Service ===========
class ReliableTTSService:
    def __init__(self):
        self.model = None
        self.model_sr = DEFAULT_SR
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_load_time = None
        self.generation_count = 0
        self.error_count = 0
        self.circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=30)
        self.last_successful_generation = None
        
        # Model health tracking
        self.memory_leak_threshold = 1000  # Reload model after this many generations
        self.last_cleanup = time.time()
        
    def is_healthy(self) -> dict:
        """Comprehensive health check"""
        health = {
            "status": "healthy",
            "model_loaded": self.model is not None,
            "device": self.device,
            "generation_count": self.generation_count,
            "error_count": self.error_count,
            "circuit_breaker_state": self.circuit_breaker.state,
            "last_generation": self.last_successful_generation.isoformat() if self.last_successful_generation else None,
            "model_age_minutes": (time.time() - self.model_load_time) / 60 if self.model_load_time else None
        }
        
        # Check for issues
        issues = []
        
        if not TTS_AVAILABLE:
            health["status"] = "error"
            issues.append("TTS library not available")
        
        if not self.model:
            health["status"] = "degraded"
            issues.append("Model not loaded")
        
        if self.circuit_breaker.state == "OPEN":
            health["status"] = "degraded"
            issues.append("Circuit breaker is OPEN")
        
        if self.device == "cuda":
            try:
                if torch.cuda.is_available():
                    memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                    memory_reserved = torch.cuda.memory_reserved() / 1024**3    # GB
                    health["gpu_memory_allocated_gb"] = round(memory_allocated, 2)
                    health["gpu_memory_reserved_gb"] = round(memory_reserved, 2)
                    
                    if memory_allocated > 8:  # More than 8GB allocated
                        health["status"] = "degraded"
                        issues.append("High GPU memory usage")
                else:
                    health["status"] = "degraded"
                    issues.append("CUDA unavailable but expected")
            except:
                issues.append("GPU status check failed")
        
        health["issues"] = issues
        return health
    
    def cleanup_if_needed(self):
        """Cleanup memory and reload model if needed"""
        try:
            # Check if we need cleanup based on generation count
            if self.generation_count > self.memory_leak_threshold:
                logger.info(f"Cleaning up model after {self.generation_count} generations")
                self.reload_model()
                return
            
            # Check GPU memory if available
            if self.device == "cuda" and torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                if memory_allocated > 10:  # More than 10GB
                    logger.info(f"Cleaning up due to high GPU memory usage: {memory_allocated:.1f}GB")
                    self.reload_model()
                    return
            
            # Periodic cleanup every hour
            if time.time() - self.last_cleanup > 3600:  # 1 hour
                logger.info("Periodic model cleanup")
                torch.cuda.empty_cache() if self.device == "cuda" else None
                self.last_cleanup = time.time()
                
        except Exception as e:
            logger.error(f"Cleanup check failed: {e}")
    
    def ensure_model_loaded(self) -> bool:
        """Ensure model is loaded and healthy"""
        if not TTS_AVAILABLE:
            return False
            
        if self.model is None:
            return self.load_model()
        
        return True
    
    def load_model(self) -> bool:
        """Load TTS model with error handling"""
        try:
            logger.info(f"Loading TTS model on {self.device}...")
            
            # Clean up existing model
            if self.model:
                del self.model
                if self.device == "cuda":
                    torch.cuda.empty_cache()
            
            # Load fresh model
            self.model = ChatterboxTTS.from_pretrained(device=self.device)
            self.model_sr = getattr(self.model, "sr", DEFAULT_SR)
            self.model_load_time = time.time()
            self.generation_count = 0
            
            logger.info(f"Model loaded successfully. Sample rate: {self.model_sr}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load TTS model: {e}")
            self.model = None
            return False
    
    def reload_model(self):
        """Force reload model for cleanup"""
        logger.info("Reloading model for cleanup...")
        self.load_model()
    
    def generate_audio_reliable(self, text: str, voice_path: Optional[Path] = None, chunk_size: int = 800, pause_seconds: float = 0.1) -> bytes:
        """Generate audio with reliability checks"""
        if not self.circuit_breaker.can_execute():
            raise HTTPException(status_code=503, detail="Service temporarily unavailable (circuit breaker OPEN)")
        
        try:
            # Ensure model is ready
            if not self.ensure_model_loaded():
                raise Exception("TTS model unavailable")
            
            # Cleanup if needed
            self.cleanup_if_needed()
            
            # Generate audio
            result = self._generate_audio_internal(text, voice_path, chunk_size, pause_seconds)
            
            # Record success
            self.generation_count += 1
            self.last_successful_generation = dt.datetime.now(dt.timezone.utc)
            self.circuit_breaker.record_success()
            
            return result
            
        except Exception as e:
            self.error_count += 1
            self.circuit_breaker.record_failure()
            logger.error(f"Audio generation failed: {e}")
            raise
    
    def _generate_audio_internal(self, text: str, voice_path: Optional[Path] = None, chunk_size: int = 800, pause_seconds: float = 0.1) -> bytes:
        """Internal audio generation - same as original but with padding"""
        text = self._normalize_text(text)
        chunks = self._split_into_chunks(text, max_len=chunk_size)
        
        voice_name = voice_path.stem if voice_path else "default"
        logger.info(f"Generating {voice_name}: {len(chunks)} chunks (text_len={len(text)})")
        
        # Process voice prompt if provided
        proc_prompt = None
        proc_prompt_str = None
        if voice_path:
            proc_prompt = self._ensure_mono_resampled(voice_path, target_sr=self.model_sr)
            proc_prompt_str = str(proc_prompt)
        
        try:
            # Pre-create pause tensor
            pause = torch.zeros((1, int(self.model_sr * pause_seconds))) if pause_seconds > 0 else None
            
            # Generate audio for each chunk
            wav_segments = []
            for i, chunk in enumerate(chunks, 1):
                logger.debug(f"  {voice_name} chunk {i}/{len(chunks)}: {len(chunk)} chars")
                
                if proc_prompt_str:
                    seg = self.model.generate(chunk, audio_prompt_path=proc_prompt_str)
                else:
                    seg = self.model.generate(chunk)
                
                if seg.dim() == 1:
                    seg = seg.unsqueeze(0)
                
                seg = seg.to(torch.float32).cpu()
                wav_segments.append(seg)
                
                # Add pause between chunks (but not after last)
                if pause is not None and i < len(chunks):
                    wav_segments.append(pause)
            
            # Concatenate all segments
            full_wav = torch.cat(wav_segments, dim=1)
            
            # Add 5-second silence padding at the end to prevent any cutoff
            # This ensures even aggressive MP3 encoders won't cut the audio
            padding_samples = int(self.model_sr * 5.0)
            padding = torch.zeros((1, padding_samples))
            full_wav = torch.cat([full_wav, padding], dim=1)
            
            # Convert to MP3 using in-memory processing
            wav_int16 = (full_wav * 32767).clamp(-32768, 32767).to(torch.int16)
            
            wav_buffer = io.BytesIO()
            ta.save(wav_buffer, wav_int16, self.model_sr, format="wav")
            wav_buffer.seek(0)
            
            # Convert to MP3 with multiple safety measures
            audio = AudioSegment.from_wav(wav_buffer)
            
            # Add an additional 1 second of silence using pydub as extra insurance
            silence = AudioSegment.silent(duration=1000, frame_rate=self.model_sr)
            audio = audio + silence
            
            mp3_buffer = io.BytesIO()
            # Use highest quality encoding settings to prevent any frame loss
            audio.export(mp3_buffer, format="mp3", 
                        codec="libmp3lame",
                        bitrate="320k",  # Maximum bitrate for best quality
                        parameters=["-q:a", "0",  # Highest quality VBR
                                   "-b:a", "320k",  # Force 320k bitrate
                                   "-ar", str(self.model_sr),  # Explicit sample rate
                                   "-ac", "1"])  # Mono audio
            mp3_buffer.seek(0)
            
            result = mp3_buffer.read()
            logger.info(f"Completed {voice_name}: {len(result)} bytes")
            return result
                
        finally:
            # Clean up temp file
            if proc_prompt and proc_prompt.exists():
                try:
                    proc_prompt.unlink()
                except:
                    pass
    
    def _normalize_text(self, t: str) -> str:
        """Normalize text for TTS processing."""
        t = unicodedata.normalize("NFKC", t)
        t = t.replace("—", "-")
        t = t.replace(""", '"').replace(""", '"').replace("'", "'").replace("'", "'")
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
        return t

    def _split_into_chunks(self, t: str, max_len: int = 800) -> List[str]:
        """Split text into chunks on sentence boundaries."""
        sentences = re.split(r'(?<=[.!?])\s+', t)
        chunks, cur = [], ""
        
        for s in sentences:
            if len(s) > max_len:
                parts = re.split(r'(?<=[,;:])\s+', s)
                for part in parts:
                    if len(part) > max_len:
                        while len(part) > max_len:
                            chunks.append(part[:max_len])
                            part = part[max_len:]
                        if part:
                            cur = part
                    elif len(cur) + len(part) + 1 <= max_len:
                        cur = (cur + " " + part).strip()
                    else:
                        if cur:
                            chunks.append(cur)
                        cur = part
            elif len(cur) + len(s) + 1 <= max_len:
                cur = (cur + " " + s).strip()
            else:
                if cur:
                    chunks.append(cur)
                cur = s
        
        if cur:
            chunks.append(cur)
        
        return chunks

    def _ensure_mono_resampled(self, wav_path: Path, target_sr: int) -> Path:
        """Process WAV file: mono, resample, trim silence, normalize."""
        wav, sr = ta.load(str(wav_path))
        
        # Convert to mono
        if wav.shape[0] > 1:
            wav = torch.mean(wav, dim=0, keepdim=True)
        
        # Resample if needed
        if sr != target_sr:
            resampler = ta.transforms.Resample(orig_freq=sr, new_freq=target_sr)
            wav = resampler(wav)
            sr = target_sr
        
        # Convert to AudioSegment for silence trimming
        wav_np = wav.squeeze(0).numpy()
        seg = AudioSegment(
            (wav_np * 32767.0).astype("int16").tobytes(),
            frame_rate=sr, sample_width=2, channels=1
        )
        
        # Trim silence
        seg = seg.strip_silence(silence_len=200, silence_thresh=-40)
        
        # Back to tensor and normalize
        samples = torch.tensor(seg.get_array_of_samples(), dtype=torch.float32) / 32767.0
        wav = samples.unsqueeze(0)
        peak = wav.abs().max().item()
        if peak > 0:
            wav = wav / peak * 0.9
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", dir=OUT_DIR, delete=False) as tmp:
            proc_path = Path(tmp.name)
        ta.save(str(proc_path), wav, sr)
        return proc_path

# ================== Global State ===================
tts_service = ReliableTTSService()

# ================== FastAPI Setup ==================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting reliable voice generator service...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Voices directory: {VOICES_DIR}")
    logger.info(f"Output directory: {OUT_DIR}")
    logger.info(f"Using device: {tts_service.device}")
    
    # Clean up old processed files
    if VOICES_DIR.exists():
        for proc_file in VOICES_DIR.glob("*.proc.wav"):
            try:
                proc_file.unlink()
            except:
                pass
    
    # Pre-load model
    if TTS_AVAILABLE:
        logger.info("Pre-loading TTS model...")
        if tts_service.load_model():
            logger.info("✅ TTS model loaded successfully")
        else:
            logger.error("❌ Failed to pre-load TTS model")
    
    logger.info("Reliable voice generator service ready")

    yield

    # Shutdown
    logger.info("Shutting down reliable voice generator service...")

app = FastAPI(title="Reliable TTS API", version="2.0", lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================== Request Models ==================
class SynthesizeRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voice: Optional[str] = Field(None, description="Voice name (without .wav)")
    chunk_size: Optional[int] = Field(400, description="Max chunk size (smaller=better quality, 300-600 recommended)")
    pause_seconds: Optional[float] = Field(0.15, description="Pause between chunks")

class SynthesizeAllRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voices: Optional[List[str]] = Field(None, description="List of voices to use (None = all)")
    chunk_size: Optional[int] = Field(400, description="Max chunk size (smaller=better quality, 300-600 recommended)")
    pause_seconds: Optional[float] = Field(0.15, description="Pause between chunks")

# ================== API Endpoints ==================
@app.get("/health")
def health():
    """Comprehensive health check."""
    return tts_service.is_healthy()

@app.get("/voices")
def list_voices():
    """List available voices."""
    if not VOICES_DIR.exists():
        return {"voices": []}
    
    voices = sorted([
        p.stem for p in VOICES_DIR.glob("*.wav") 
        if p.is_file() and not p.name.endswith('.proc.wav')
    ])
    return {"voices": voices}

@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    """Synthesize text with a single voice - reliable version."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    
    try:
        # Find voice file if specified
        voice_path = None
        if req.voice:
            voice_path = VOICES_DIR / f"{req.voice}.wav"
            if not voice_path.exists():
                voice_path = VOICES_DIR / req.voice
                if not voice_path.exists():
                    raise HTTPException(status_code=404, detail=f"Voice not found: {req.voice}")
        
        logger.info(f"Reliable synthesis: voice={req.voice or 'default'}, chunk_size={req.chunk_size or 400}, text_len={len(req.text)}")
        
        mp3_bytes = tts_service.generate_audio_reliable(
            req.text, 
            voice_path, 
            chunk_size=req.chunk_size or 400,
            pause_seconds=req.pause_seconds or 0.15
        )
        
        filename = f"{req.voice or 'default'}_tts.mp3"
        return StreamingResponse(
            io.BytesIO(mp3_bytes),
            media_type="audio/mpeg",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Synthesis failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/synthesize-all")
def synthesize_all(req: SynthesizeAllRequest):
    """Synthesize text with all (or specified) voices - reliable version."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    
    # Get list of voices to use
    if req.voices:
        voices = req.voices
    else:
        voices = [p.stem for p in VOICES_DIR.glob("*.wav") 
                 if p.is_file() and not p.name.endswith('.proc.wav')]
    
    if not voices:
        raise HTTPException(status_code=404, detail="No voices found")
    
    chunk_size = req.chunk_size or 400
    pause_seconds = req.pause_seconds or 0.15
    
    logger.info(f"Reliable synthesize-all: {len(voices)} voices, chunk_size={chunk_size}, text_len={len(req.text)}")
    
    # Generate audio for each voice
    zip_buffer = io.BytesIO()
    errors = []
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        for voice in voices:
            try:
                voice_path = VOICES_DIR / f"{voice}.wav"
                if not voice_path.exists():
                    voice_path = VOICES_DIR / voice
                    if not voice_path.exists():
                        logger.warning(f"Voice not found: {voice}")
                        errors.append({"voice": voice, "error": "File not found"})
                        continue
                
                logger.info(f"Generating {voice}...")
                mp3_bytes = tts_service.generate_audio_reliable(req.text, voice_path, chunk_size, pause_seconds)
                zf.writestr(f"{voice}.mp3", mp3_bytes)
                
            except Exception as e:
                logger.error(f"Voice {voice} failed: {e}")
                errors.append({"voice": voice, "error": str(e)})
        
        # Add manifest
        manifest = {
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "text_length": len(req.text),
            "chunk_size": chunk_size,
            "voices_requested": voices,
            "voices_completed": [v for v in voices if not any(e["voice"] == v for e in errors)],
            "errors": errors,
            "generation_count": tts_service.generation_count
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    
    zip_buffer.seek(0)
    filename = f"tts_bundle_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d_%H%M%S')}.zip"
    
    return StreamingResponse(
        zip_buffer,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'}
    )

# ================== Main ==================
if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting reliable TTS API on port {PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, reload=False, timeout_keep_alive=3600)
