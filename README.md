# VocalClean Studio

VocalClean analyzes isolated vocals on a FastAPI server and displays candidate inhales in a React and WaveSurfer editor. Upload a WAV, MP3, or FLAC, or use the synthetic demo loaded on startup.

## Run locally

Requirements are Python 3.11+, Node.js 20+, and FFmpeg on PATH for MP3 export.

```bash
npm --prefix frontend ci
npm --prefix frontend run build
python -m venv .venv
.venv/bin/pip install -r backend/requirements.txt
.venv/bin/python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 3000
```

Visit http://127.0.0.1:3000. On Windows, use the executables in `.venv/Scripts`.

## Edit a recording

1. Upload or drop a mono or stereo vocal recording up to 64 MB and 5 minutes.
2. Change detection sensitivity and optionally include long inhales. Click a region or its play button to audition it. Click **Keep** or **Reduce** to override the automatic selection.
3. Choose attenuation or silence. Switch between **Original** and **Cleaned** to compare from the current playhead position.
4. Export as WAV or MP3. WAV retains the source sample rate and channel count, and the input PCM bit depth where supported. Compressed input without a source PCM bit depth exports as 24-bit WAV.

The detector scores noise-like frames with RMS energy, spectral flatness, high-frequency energy, and zero-crossing rate. Its scores are heuristic, and singers and consonants can produce false detections. The demo is synthetic. A trained CNN and validation on annotated singing recordings are future work.

The original upload stays intact. The renderer applies a short raised-cosine fade at both ends of each selected region and preserves the sample count. Jobs run in a single server process and expire after one hour. The cleanup task removes expired temporary files after a ten-minute grace period. This prototype uses local temporary storage and has no accounts or durable job database.
