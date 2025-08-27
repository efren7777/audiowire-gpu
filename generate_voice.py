#!/usr/bin/env python3
"""
Simple TTS HTTP API - Direct and Fast
- /health                : quick status
- /voices                : list voices found in VOICES_DIR
- /synthesize            : synthesize one voice -> returns MP3
- /synthesize-all        : synthesize all voices -> returns ZIP of MP3s

Environment variables:
- VOICES_DIR: directory containing *.wav prompt files (default: /home/efrench/prod/v2/voices_wav)
- OUT_DIR   : directory for temp files (default: /home/efrench/prod/v2/scratch/voice_output)
- PORT      : uvicorn port (default 8000)
"""

import os
import io
import re
import sys
import json
import zipfile
import logging
import datetime as dt
import pytz
from pathlib import Path
from typing import Optional, List
import unicodedata
import tempfile

import torch
import torchaudio as ta
from pydub import AudioSegment

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

# ================== Configuration ==================
VOICES_DIR = Path(os.getenv("VOICES_DIR", "/home/efrench/prod/v2/voices_wav"))
OUT_DIR = Path(os.getenv("OUT_DIR", "/home/efrench/prod/v2/scratch/voice_output"))
PORT = int(os.getenv("PORT", "8000"))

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
logger = logging.getLogger("voice_generator")

# ================== TTS Model =================
from chatterbox.tts import ChatterboxTTS

# ================== Global State ===================
device = "cuda" if torch.cuda.is_available() else "cpu"
# Remove global model - will load fresh for each request
# model: Optional[ChatterboxTTS] = None
# model_sr: Optional[int] = None
DEFAULT_SR = 24000  # Default sample rate

# ================== FastAPI Setup ==================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting voice generator service...")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Voices directory: {VOICES_DIR}")
    logger.info(f"Output directory: {OUT_DIR}")
    logger.info(f"Using device: {device}")
    
    # Clean up any old .proc.wav files
    if VOICES_DIR.exists():
        for proc_file in VOICES_DIR.glob("*.proc.wav"):
            try:
                proc_file.unlink()
            except:
                pass
    
    # Don't preload model - will load fresh for each request
    logger.info("Service ready - model will be loaded fresh for each request")

    yield

    # Shutdown
    logger.info("Shutting down voice generator service...")

app = FastAPI(title="TTS API", version="1.0", lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ================== Helper Functions ==================
def normalize_text(t: str) -> str:
    """Normalize text for TTS processing."""
    t = unicodedata.normalize("NFKC", t)
    t = t.replace("—", "-")
    t = t.replace(""", '"').replace(""", '"').replace("'", "'").replace("'", "'")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t

def split_into_chunks(t: str, max_len: int = 800) -> List[str]:
    """
    Split text into chunks on sentence boundaries.
    Larger chunks = fewer model calls = faster processing.
    
    800 chars ≈ 150 words ≈ 30-40 seconds of speech
    This is aggressive but should work well for most models.
    """
    sentences = re.split(r'(?<=[.!?])\s+', t)
    chunks, cur = [], ""
    
    for s in sentences:
        # If single sentence is too long, split on commas or other punctuation
        if len(s) > max_len:
            # Try to split on commas, semicolons, or colons
            parts = re.split(r'(?<=[,;:])\s+', s)
            for part in parts:
                if len(part) > max_len:
                    # If still too long, force split at max_len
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

def ensure_mono_resampled(wav_path: Path, target_sr: int) -> Path:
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

def generate_audio(text: str, voice_path: Optional[Path] = None, chunk_size: int = 800, pause_seconds: float = 0.1) -> bytes:
    """
    Generate audio for text using specified voice, return MP3 bytes.
    Loads model fresh for each request to avoid bad states.
    
    Args:
        text: Text to synthesize
        voice_path: Path to voice WAV file
        chunk_size: Max characters per chunk (larger = faster but may drift)
        pause_seconds: Pause between chunks (smaller = more natural flow)
    """
    text = normalize_text(text)
    chunks = split_into_chunks(text, max_len=chunk_size)
    
    voice_name = voice_path.stem if voice_path else "default"
    logger.info(f"Processing {voice_name}: {len(chunks)} chunks (text_len={len(text)}, chunk_size={chunk_size})")
    
    # Load model fresh for this request
    logger.info(f"Loading TTS model fresh for {voice_name}...")
    try:
        model = ChatterboxTTS.from_pretrained(device=device)
        model_sr = getattr(model, "sr", DEFAULT_SR)
        logger.info(f"Model loaded successfully for {voice_name}. sample_rate={model_sr}")
    except Exception as e:
        logger.error(f"Failed to load TTS model for {voice_name}: {e}")
        raise
    
    # Process voice prompt if provided
    proc_prompt = None
    proc_prompt_str = None
    if voice_path:
        proc_prompt = ensure_mono_resampled(voice_path, target_sr=model_sr)
        proc_prompt_str = str(proc_prompt)
        logger.debug(f"Processed prompt for {voice_path.name}")
    
    try:
        # Pre-create pause tensor (reuse for all chunks)
        pause = torch.zeros((1, int(model_sr * pause_seconds))) if pause_seconds > 0 else None
        
        # Generate audio for each chunk
        wav_segments = []
        for i, chunk in enumerate(chunks, 1):
            logger.debug(f"  {voice_name} chunk {i}/{len(chunks)}: {len(chunk)} chars")
            
            if proc_prompt_str:
                seg = model.generate(chunk, audio_prompt_path=proc_prompt_str)
            else:
                seg = model.generate(chunk)
            
            if seg.dim() == 1:
                seg = seg.unsqueeze(0)
            
            # Keep as float32 from the start
            seg = seg.to(torch.float32).cpu()
            wav_segments.append(seg)
            
            # Add pause between chunks (but not after last)
            if pause is not None and i < len(chunks):
                wav_segments.append(pause)
        
        # Concatenate all segments
        full_wav = torch.cat(wav_segments, dim=1)
        
        # Convert to MP3 using in-memory processing
        # Convert to int16 for WAV
        wav_int16 = (full_wav * 32767).clamp(-32768, 32767).to(torch.int16)
        
        # Use in-memory buffer instead of temp file
        wav_buffer = io.BytesIO()
        ta.save(wav_buffer, wav_int16, model_sr, format="wav")
        wav_buffer.seek(0)
        
        # Convert to MP3
        audio = AudioSegment.from_wav(wav_buffer)
        mp3_buffer = io.BytesIO()
        audio.export(mp3_buffer, format="mp3", bitrate="192k", parameters=["-threads", "2"])
        mp3_buffer.seek(0)
        
        logger.info(f"Completed {voice_name}: {len(mp3_buffer.getvalue())} bytes")
        return mp3_buffer.read()
            
    finally:
        # Clean up temp file only if we created a new one
        if proc_prompt and proc_prompt.exists():
            try:
                proc_prompt.unlink()
            except:
                pass
        
        # Clean up model to free memory
        logger.info(f"Cleaning up model for {voice_name}")
        try:
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        except:
            pass

# ================== Request Models ==================
class SynthesizeRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voice: Optional[str] = Field(None, description="Voice name (without .wav)")
    chunk_size: Optional[int] = Field(800, description="Max chunk size (larger=faster, 500-1200 recommended)")
    pause_seconds: Optional[float] = Field(0.1, description="Pause between chunks")

class SynthesizeAllRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voices: Optional[List[str]] = Field(None, description="List of voices to use (None = all)")
    chunk_size: Optional[int] = Field(800, description="Max chunk size (larger=faster, 500-1200 recommended)")
    pause_seconds: Optional[float] = Field(0.1, description="Pause between chunks")

# ================== API Endpoints ==================
@app.get("/health")
def health():
    """Check if service is ready."""
    return {
        "status": "ok",  # Always ready since we load model per request
        "device": device,
        "sample_rate": DEFAULT_SR,
        "mode": "fresh-per-request"
    }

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
    """Synthesize text with a single voice."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Empty text")
    
    try:
        # Find voice file if specified
        voice_path = None
        if req.voice:
            voice_path = VOICES_DIR / f"{req.voice}.wav"
            if not voice_path.exists():
                # Try with .wav already in name
                voice_path = VOICES_DIR / req.voice
                if not voice_path.exists():
                    raise HTTPException(status_code=404, detail=f"Voice not found: {req.voice}")
        
        logger.info(f"Synthesizing with voice: {req.voice or 'default'}, chunk_size: {req.chunk_size or 800}")
        mp3_bytes = generate_audio(
            req.text, 
            voice_path, 
            chunk_size=req.chunk_size or 800,
            pause_seconds=req.pause_seconds or 0.1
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
    """Synthesize text with all (or specified) voices, return as ZIP."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    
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
    
    chunk_size = req.chunk_size or 800
    pause_seconds = req.pause_seconds or 0.1
    
    logger.info(f"Synthesizing with {len(voices)} voices, chunk_size: {chunk_size}")
    
    # Generate audio for each voice
    zip_buffer = io.BytesIO()
    errors = []
    
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        # Process each custom voice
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
                mp3_bytes = generate_audio(req.text, voice_path, chunk_size, pause_seconds)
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
            "errors": errors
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
    logger.info(f"Starting TTS API on port {PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, reload=False)