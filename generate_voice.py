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
LOG_FILE = LOG_DIR / f"{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d')}.log"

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
model: Optional[ChatterboxTTS] = None
model_sr: Optional[int] = None

# ================== FastAPI Setup ==================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global model, model_sr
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
    
    logger.info("Loading TTS model...")
    try:
        model = ChatterboxTTS.from_pretrained(device=device)
        model_sr = getattr(model, "sr", 24000)
        logger.info(f"Model loaded successfully. sample_rate={model_sr}")
    except Exception as e:
        logger.error(f"Failed to load TTS model: {e}")
        raise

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

def split_into_chunks(t: str, max_len: int = 450) -> List[str]:
    """
    Split text into chunks on sentence boundaries.
    
    450 chars ≈ 80-90 words ≈ 15-20 seconds of speech
    This is a sweet spot that balances speed and quality.
    """
    sentences = re.split(r'(?<=[.!?])\s+', t)
    chunks, cur = [], ""
    
    for s in sentences:
        # If single sentence is too long, split on punctuation
        if len(s) > max_len:
            # First try semicolons and colons
            parts = re.split(r'(?<=[;:])\s+', s)
            if len(parts) == 1:
                # If no semicolons/colons, try commas
                parts = re.split(r'(?<=[,])\s+', s)
            
            for part in parts:
                if len(part) > max_len:
                    # If still too long, force split at word boundaries
                    words = part.split()
                    temp_chunk = ""
                    for word in words:
                        if len(temp_chunk) + len(word) + 1 <= max_len:
                            temp_chunk = (temp_chunk + " " + word).strip()
                        else:
                            if temp_chunk:
                                chunks.append(temp_chunk)
                            temp_chunk = word
                    if temp_chunk:
                        if cur and len(cur) + len(temp_chunk) + 1 <= max_len:
                            cur = (cur + " " + temp_chunk).strip()
                        else:
                            if cur:
                                chunks.append(cur)
                            cur = temp_chunk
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
    
    # Log chunk statistics for debugging
    if chunks:
        avg_len = sum(len(c) for c in chunks) / len(chunks)
        logger.debug(f"Chunking stats: {len(chunks)} chunks, avg {avg_len:.0f} chars, max {max(len(c) for c in chunks)} chars")
    
    return chunks

def ensure_mono_resampled(wav_path: Path, target_sr: int, max_duration_seconds: float = 15.0) -> Path:
    """
    Process WAV file: mono, resample, trim silence, normalize, and limit duration.
    Returns a persistent processed file that won't be deleted.
    
    Args:
        wav_path: Path to input WAV file
        target_sr: Target sample rate
        max_duration_seconds: Maximum duration to keep (default 15 seconds)
    """
    # Create a cache directory for processed files
    cache_dir = OUT_DIR / ".voice_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    
    # Create a unique filename for this processed version
    cache_filename = f"{wav_path.stem}_{target_sr}hz_{max_duration_seconds}s.proc.wav"
    proc_path = cache_dir / cache_filename
    
    # Check if already processed
    if proc_path.exists():
        # Check if source file is newer than cached version
        if proc_path.stat().st_mtime >= wav_path.stat().st_mtime:
            logger.debug(f"Using cached processed file: {proc_path.name}")
            return proc_path
    
    logger.info(f"Processing voice file: {wav_path.name}")
    
    wav, sr = ta.load(str(wav_path))
    
    # Convert to mono
    if wav.shape[0] > 1:
        wav = torch.mean(wav, dim=0, keepdim=True)
    
    # Resample if needed
    if sr != target_sr:
        resampler = ta.transforms.Resample(orig_freq=sr, new_freq=target_sr)
        wav = resampler(wav)
        sr = target_sr
    
    # Limit duration BEFORE expensive processing
    max_samples = int(max_duration_seconds * sr)
    if wav.shape[1] > max_samples:
        logger.info(f"Trimming {wav_path.name} from {wav.shape[1]/sr:.1f}s to {max_duration_seconds}s")
        # Take the first N seconds (usually the clearest part)
        wav = wav[:, :max_samples]
    
    # Convert to AudioSegment for silence trimming
    wav_np = wav.squeeze(0).numpy()
    seg = AudioSegment(
        (wav_np * 32767.0).astype("int16").tobytes(),
        frame_rate=sr, sample_width=2, channels=1
    )
    
    # Trim silence
    seg = seg.strip_silence(silence_len=200, silence_thresh=-40)
    
    # Limit duration again after silence trimming
    if len(seg) > max_duration_seconds * 1000:  # AudioSegment uses milliseconds
        seg = seg[:int(max_duration_seconds * 1000)]
    
    # Back to tensor and normalize
    samples = torch.tensor(seg.get_array_of_samples(), dtype=torch.float32) / 32767.0
    wav = samples.unsqueeze(0)
    peak = wav.abs().max().item()
    if peak > 0:
        wav = wav / peak * 0.9
    
    # Save to cache directory (persistent)
    ta.save(str(proc_path), wav, sr)
    
    logger.debug(f"Processed and cached {wav_path.name}: {len(seg)/1000:.1f}s @ {sr}Hz -> {proc_path.name}")
    return proc_path

def generate_audio(text: str, voice_path: Optional[Path] = None, chunk_size: int = 450, pause_seconds: float = 0.15) -> bytes:
    """
    Generate audio for text using specified voice, return MP3 bytes.
    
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
    
    # Process voice prompt if provided
    proc_prompt_str = None
    if voice_path:
        # Get processed prompt (will use cache if available)
        proc_prompt = ensure_mono_resampled(voice_path, target_sr=model_sr)
        proc_prompt_str = str(proc_prompt)
        # Note: We do NOT delete proc_prompt anymore - it's cached!
    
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
            
    except Exception as e:
        logger.error(f"Error generating audio for {voice_name}: {e}")
        raise

# ================== Request Models ==================
class SynthesizeRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voice: Optional[str] = Field(None, description="Voice name (without .wav)")
    chunk_size: Optional[int] = Field(450, description="Max chunk size (350-550 recommended for quality)")
    pause_seconds: Optional[float] = Field(0.15, description="Pause between chunks (0.1-0.3)")

class SynthesizeAllRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize")
    voices: Optional[List[str]] = Field(None, description="List of voices to use (None = all)")
    chunk_size: Optional[int] = Field(450, description="Max chunk size (350-550 recommended for quality)")
    pause_seconds: Optional[float] = Field(0.15, description="Pause between chunks (0.1-0.3)")

# ================== API Endpoints ==================
@app.get("/health")
def health():
    """Check if service is ready."""
    return {
        "status": "ok" if model is not None else "loading",
        "device": device,
        "sample_rate": model_sr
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
        
        logger.info(f"Synthesizing with voice: {req.voice or 'default'}, chunk_size: {req.chunk_size or 450}")
        mp3_bytes = generate_audio(
            req.text, 
            voice_path, 
            chunk_size=req.chunk_size or 450,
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
    
    chunk_size = req.chunk_size or 450
    pause_seconds = req.pause_seconds or 0.15
    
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

@app.get("/cache-info")
def cache_info():
    """Get information about the voice cache."""
    cache_dir = OUT_DIR / ".voice_cache"
    if cache_dir.exists():
        files = list(cache_dir.glob("*.proc.wav"))
        total_size = sum(f.stat().st_size for f in files) / 1e6  # MB
        return {
            "cache_dir": str(cache_dir),
            "num_files": len(files),
            "total_size_mb": round(total_size, 2),
            "files": [f.name for f in files]
        }
    else:
        return {
            "cache_dir": str(cache_dir),
            "num_files": 0,
            "total_size_mb": 0,
            "files": []
        }

@app.post("/clear-cache")
def clear_cache():
    """Clear the voice cache (useful for testing or if voices change)."""
    cache_dir = OUT_DIR / ".voice_cache"
    if cache_dir.exists():
        import shutil
        try:
            shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            return {"status": "success", "message": "Cache cleared"}
        except Exception as e:
            return {"status": "error", "message": str(e)}
    else:
        return {"status": "success", "message": "No cache to clear"}

# ================== Main ==================
if __name__ == "__main__":
    import uvicorn
    logger.info(f"Starting TTS API on port {PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, reload=False)