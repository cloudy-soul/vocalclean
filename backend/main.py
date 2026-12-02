import asyncio
import shutil
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import UUID, uuid4

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from detection import detect
from removal import apply_removal

LIMIT = 64 * 1024**2
MAX_SECONDS = 300
RETENTION_SECONDS = 3600
storage = tempfile.TemporaryDirectory(prefix="vocalclean-")
root = Path(storage.name)
jobs = {}
lock = Lock()
PCM = {"PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}


class Settings(BaseModel):
    sensitivity: int = Field(default=65, ge=0, le=100)
    remove_normal_breaths: bool = False
    removal_method: Literal["attenuate", "silence"] = "attenuate"
    attenuation_db: float = Field(default=-25, ge=-60, le=-1)
    fade_duration_ms: float = Field(default=20, ge=1, le=100)


class Processing(Settings):
    overrides: dict[str, bool] = Field(default_factory=dict, max_length=4096)


def register(original, name):
    info = sf.info(original)
    if info.format not in {"WAV", "WAVEX", "RF64", "MP3", "FLAC"}:
        raise ValueError("Choose a WAV, MP3, or FLAC recording.")
    if not 0 < info.duration <= MAX_SECONDS or not 1 <= info.channels <= 2 or not 8000 <= info.samplerate <= 192000:
        raise ValueError("Use a mono or stereo recording up to 5 minutes at 8–192 kHz.")
    audio, rate = sf.read(original, dtype="float64", always_2d=True)
    if not np.isfinite(audio).all():
        raise ValueError("The recording contains invalid audio samples.")
    monitor = original.parent / "original.wav"
    subtype = info.subtype if info.subtype in PCM else "PCM_24"
    sf.write(monitor, audio, rate, subtype=subtype)
    ident = original.parent.name
    job = {
        "id": ident, "name": name, "duration": len(audio) / rate,
        "sample_rate": rate, "channels": info.channels, "subtype": subtype,
        "detections": detect(audio, rate), "created": time.monotonic(),
    }
    with lock:
        jobs[ident] = job
    return public(job)


def public(job):
    return {key: value for key, value in job.items() if key != "created"}


def get_job(ident):
    with lock:
        job = jobs.get(str(ident))
        if job and time.monotonic() - job["created"] < RETENTION_SECONDS:
            return job
    raise HTTPException(404, "This recording has expired or is unavailable. Upload it again.")


def purge_expired():
    with lock:
        expired = [key for key, job in jobs.items() if time.monotonic() - job["created"] > RETENTION_SECONDS + 600]
        for key in expired:
            shutil.rmtree(root / key, ignore_errors=True)
            del jobs[key]


async def cleanup_loop():
    while True:
        await asyncio.sleep(60)
        await asyncio.to_thread(purge_expired)


@asynccontextmanager
async def lifespan(_app):
    cleanup = asyncio.create_task(cleanup_loop())
    try:
        yield
    finally:
        cleanup.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup


app = FastAPI(title="VocalClean", lifespan=lifespan)


def new_directory():
    folder = root / str(uuid4())
    folder.mkdir()
    return folder


@app.post("/api/audio/upload")
def upload(file: UploadFile):
    folder = new_directory()
    original = folder / "source"
    try:
        with original.open("wb") as target:
            total = 0
            while chunk := file.file.read(1024 * 1024):
                total += len(chunk)
                if total > LIMIT:
                    raise HTTPException(413, "Audio files must be 64 MB or smaller.")
                target.write(chunk)
        return register(original, Path(file.filename or "Recording").name)
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except (sf.LibsndfileError, ValueError) as exc:
        shutil.rmtree(folder, ignore_errors=True)
        message = str(exc) if isinstance(exc, ValueError) else "The file could not be decoded. Choose a valid WAV, MP3, or FLAC."
        raise HTTPException(422, message) from exc


@app.post("/api/audio/demo")
def demo():
    folder = new_directory()
    rate = 22050
    track = np.zeros(rate * 29)
    rng = np.random.default_rng(42)
    phrases = [(0.4, 2.8), (3.8, 3.2), (8.1, 3.7), (12.9, 3.8), (17.4, 3.7), (22.3, 3.7), (26.8, 1.9)]
    notes = [146.83, 174.61, 196, 164.81, 130.81, 146.83, 110]
    for (start, length), note in zip(phrases, notes):
        t = np.arange(int(length * rate)) / rate
        phase = 2 * np.pi * np.cumsum(note * (1 + .009 * np.sin(2 * np.pi * 5 * t))) / rate
        envelope = np.sin(np.pi * t / length) ** .6 * (.18 + .82 * np.abs(np.sin(2 * np.pi * 1.3 * t)) ** 2)
        vowel = np.sin(phase) + .35 * np.sin(2 * phase) + .2 * np.sin(3 * phase) + .12 * np.sin(5 * phase)
        offset = int(start * rate)
        track[offset:offset + len(t)] += .42 * envelope * vowel
    for start, length, amplitude in [(3.34, .31, .14), (7.34, .65, .10), (12.43, .29, .23), (16.88, .26, .10), (21.34, .64, .13), (26.32, .22, .15)]:
        noise = rng.normal(0, amplitude, int(length * rate))
        offset = int(start * rate)
        track[offset:offset + len(noise)] += noise * np.hanning(len(noise))
    original = folder / "source"
    sf.write(original, track, rate, format="WAV", subtype="PCM_24")
    return register(original, "Studio demo.wav")


@app.post("/api/audio/{ident}/analyze")
@app.get("/api/audio/{ident}/status")
def status(ident: UUID):
    return {"status": "ready", **public(get_job(ident))}


@app.get("/api/audio/{ident}/detections")
def detections(ident: UUID):
    return {"detections": get_job(ident)["detections"]}


@app.get("/api/audio/{ident}/original")
def original_audio(ident: UUID):
    get_job(ident)
    return FileResponse(root / str(ident) / "original.wav", media_type="audio/wav")


@app.post("/api/audio/{ident}/process")
def process(ident: UUID, settings: Processing):
    job = get_job(ident)
    folder = root / str(ident)
    audio, rate = sf.read(folder / "source", dtype="float64", always_2d=True)
    apply_removal(audio, rate, job["detections"], settings)
    version = str(uuid4())
    sf.write(folder / f"{version}.wav", audio, rate, subtype=job["subtype"])
    return {"version": version}


@app.get("/api/audio/{ident}/download")
def download(ident: UUID, version: UUID, format: Literal["wav", "mp3"] = "wav", attachment: bool = True):
    job = get_job(ident)
    source = root / str(ident) / f"{version}.wav"
    if not source.is_file():
        raise HTTPException(404, "Generate a preview before exporting.")
    if format == "mp3":
        with tempfile.NamedTemporaryFile(suffix=".mp3", dir=source.parent, delete=False) as temporary:
            encoded = Path(temporary.name)
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-codec:a", "libmp3lame",
                            "-q:a", "2", str(encoded)], check=True, capture_output=True, timeout=40)
        except (OSError, subprocess.SubprocessError) as exc:
            encoded.unlink(missing_ok=True)
            raise HTTPException(503, "MP3 encoding is unavailable. WAV export is available.") from exc
        return FileResponse(encoded, media_type="audio/mpeg", filename=f"{Path(job['name']).stem}-cleaned.mp3",
                            background=BackgroundTask(encoded.unlink, missing_ok=True))
    return FileResponse(source, media_type="audio/wav", filename=f"{Path(job['name']).stem}-cleaned.wav" if attachment else None)


dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
if dist.exists():
    app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
