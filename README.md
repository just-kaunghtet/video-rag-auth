# vidauth — video I/O, shots, ASR, OCR

Local, low-VRAM (RTX 4050 Laptop, 6 GB) pipeline for the first three development steps of the
video claim-authentication project. Everything is cached per video, so runs are resumable and a
config change only recomputes what it affects.

## Layout

```
configs/default.yaml        all tunable parameters
src/vidauth/
  config.py  schemas.py     typed config + cache records (the Step-3 interface)
  cache.py                  data/cache/<video_id>/<stage>.json, atomic writes, param hashes
  scheduler.py  stages.py   stage-major runner (one heavy model resident at a time)
  io/       probe.py        ffprobe -> VideoMeta (rotation-aware, sha256)
            normalize.py    360p proxy video + 16 kHz mono wav
            frames.py       ffmpeg frame extraction, Unicode-safe image reading
  shots/    detect.py       PySceneDetect (content | adaptive) on the proxy
  asr/      transcribe.py   faster-whisper, word timestamps, VAD, CPU fallback,
                            hallucination filter, no_speech / low_conf flags,
                            speech_boundaries() for Step-2 segmentation
  ocr/      engine.py       RapidOCR (CPU/ONNX, Chinese+English) adapter
            extract.py      1 fps frames, near-duplicate skipping
            tracks.py       merge detections into tracks; subtitle/overlay/watermark tags
  report.py  cli.py         coverage report and the `vidauth` command
tests/                      15 tests (incl. end-to-end on a synthetic video)
```

## Setup (Windows or Linux)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
winget install Gyan.FFmpeg                            # Linux: apt install ffmpeg
```

GPU Whisper needs CUDA 12 runtime libraries. On Windows, if `faster-whisper` reports a missing
cuBLAS/cuDNN DLL: `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` (versions must match your
ctranslate2 release). If the GPU fails, ASR falls back to CPU int8 automatically.

## Usage

```bash
# put videos in data/raw/videos/  (video_id = file name without extension)
vidauth run --limit 5                                  # all stages on 5 videos
vidauth run --stages probe media shots                 # CPU-only stages
vidauth run --stages asr                               # GPU stage (Ollama models are unloaded first)
vidauth run --ids video_xxx --force                     # recompute one video
vidauth report                                         # modality coverage -> data/cache/_coverage_report.json
pytest                                                 # 15 tests
```

Order is `probe -> media -> shots -> asr -> ocr`. Each stage finishes for ALL videos before the next
starts, and GPU memory is released in between. Failures are logged to `data/cache/_errors.jsonl`
and do not stop the batch.

## Outputs per video (`data/cache/<video_id>/`)

| File | Content |
|---|---|
| `probe.json` | duration, fps, display size, audio presence, sha256 |
| `media.json`, `proxy.mp4`, `audio.wav` | 360p proxy, 16 kHz mono audio |
| `shots.json` | contiguous shots `[start, end]`, `cuts` |
| `asr.json` | segments with word timestamps/probabilities, language, flags |
| `ocr.json` | text tracks: text, first/last seen, bbox, persistence, tag |

Helpers for Step 2/3: `AsrResult.text_in(t0, t1)`, `OcrResult.tracks_in(t0, t1)`,
`asr.transcribe.speech_boundaries(result)`, `ShotResult.cuts`.

## Notes

- OCR reads the original video at 720p (subtitles need resolution); shots use the proxy.
- OCR tags are heuristics: check a sample before trusting `watermark_candidate` / `subtitle`.
- Downstream (VLM) stages should call Ollama only after these stages have finished.
