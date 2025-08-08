import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import webrtcvad

try:
    import mediapipe as mp  # type: ignore
    MP_FACE_DET = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.5)
except Exception:
    MP_FACE_DET = None

# Haar cascade fallback if mediapipe is unavailable
HAAR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml") if hasattr(cv2, 'data') else None


@dataclass
class Segment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


MIN_CLIP_S = 20.0
MAX_CLIP_S = 30.0


def run_cmd(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)


def download_youtube(url: str, out_dir: str) -> Optional[str]:
    out_tmpl = os.path.join(out_dir, "%(title).80s-%(id)s.%(ext)s")
    try:
        run_cmd(["yt-dlp", "-f", "bv*+ba/b", "--merge-output-format", "mp4", "-o", out_tmpl, url])
    except Exception:
        return None
    # pick first mp4
    for f in os.listdir(out_dir):
        if f.endswith(".mp4"):
            return os.path.join(out_dir, f)
    return None


def extract_wav_for_vad(src_path: str, wav_path: str) -> None:
    run_cmd([
        "ffmpeg", "-y", "-i", src_path,
        "-ac", "1", "-ar", "16000", "-f", "s16le", wav_path
    ])


def read_pcm(wav_path: str) -> bytes:
    with open(wav_path, "rb") as f:
        return f.read()


def vad_segments(pcm: bytes, sample_rate: int = 16000, frame_ms: int = 30) -> List[Segment]:
    vad = webrtcvad.Vad(2)  # 0-3, 3 is most aggressive
    frame_bytes = int(sample_rate * (frame_ms / 1000.0) * 2)
    num_frames = len(pcm) // frame_bytes

    active: List[Tuple[int, int]] = []
    in_speech = False
    seg_start_idx = 0

    for i in range(num_frames):
        frame = pcm[i * frame_bytes:(i + 1) * frame_bytes]
        is_speech = vad.is_speech(frame, sample_rate)
        if is_speech and not in_speech:
            in_speech = True
            seg_start_idx = i
        elif not is_speech and in_speech:
            in_speech = False
            active.append((seg_start_idx, i))

    if in_speech:
        active.append((seg_start_idx, num_frames))

    # Convert to seconds and merge short gaps, enforce min/max
    segments: List[Segment] = []
    for a, b in active:
        start = a * frame_ms / 1000.0
        end = b * frame_ms / 1000.0
        segments.append(Segment(start, end))

    # Merge close segments (< 1.0s gap)
    merged: List[Segment] = []
    for seg in segments:
        if not merged:
            merged.append(seg)
        else:
            if seg.start - merged[-1].end < 1.0:
                merged[-1].end = seg.end
            else:
                merged.append(seg)

    # Expand to min length and split if needed
    final: List[Segment] = []
    for m in merged:
        if m.duration < MIN_CLIP_S:
            continue
        if m.duration <= MAX_CLIP_S:
            final.append(m)
        else:
            # split into chunks of MAX_CLIP_S with overlap of 1s to avoid cut-offs
            start = m.start
            while start + MIN_CLIP_S <= m.end:
                end = min(start + MAX_CLIP_S, m.end)
                if end - start >= MIN_CLIP_S:
                    final.append(Segment(start, end))
                start = end
    return final


def detect_faces_on_frames(video_path: str, times_s: List[float], frame_wh: Tuple[int, int]) -> List[Optional[Tuple[int, int, int, int]]]:
    cap = cv2.VideoCapture(video_path)
    faces: List[Optional[Tuple[int, int, int, int]]] = []

    for t in times_s:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, frame = cap.read()
        if not ok:
            faces.append(None)
            continue
        if MP_FACE_DET is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = MP_FACE_DET.process(rgb)
            if result.detections:
                det = max(result.detections, key=lambda d: d.score[0] if d.score else 0)
                rel = det.location_data.relative_bounding_box
                x = max(0, int(rel.xmin * frame.shape[1]))
                y = max(0, int(rel.ymin * frame.shape[0]))
                w = max(1, int(rel.width * frame.shape[1]))
                h = max(1, int(rel.height * frame.shape[0]))
                faces.append((x, y, w, h))
                continue
        if HAAR is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            dets = HAAR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
            if len(dets) > 0:
                x, y, w, h = max(dets, key=lambda d: d[2]*d[3])
                faces.append((int(x), int(y), int(w), int(h)))
                continue
        faces.append(None)

    cap.release()
    return faces


def robust_crop_from_faces(faces: List[Optional[Tuple[int, int, int, int]]], frame_wh: Tuple[int, int]) -> Optional[Tuple[int, int, int, int]]:
    xs, ys, ws, hs = [], [], [], []
    for f in faces:
        if f is None:
            continue
        x, y, w, h = f
        xs.append(x + w / 2)
        ys.append(y + h / 2)
        ws.append(w)
        hs.append(h)
    if not xs:
        return None
    cx = int(np.median(xs))
    cy = int(np.median(ys))
    w = int(np.percentile(ws, 90))
    h = int(np.percentile(hs, 90))

    # Expand margins to include head movement
    scale = 2.2
    cw = int(w * scale)
    ch = int(h * scale)

    # Ensure square-ish crop for social formats, but preserve within frame
    crop_w = cw
    crop_h = ch

    frame_w, frame_h = frame_wh
    x0 = max(0, cx - crop_w // 2)
    y0 = max(0, cy - crop_h // 2)
    x0 = min(x0, frame_w - crop_w)
    y0 = min(y0, frame_h - crop_h)

    x0 = max(0, x0)
    y0 = max(0, y0)
    crop_w = min(crop_w, frame_w)
    crop_h = min(crop_h, frame_h)

    return (x0, y0, crop_w, crop_h)


def ffmpeg_make_clip(src_path: str, out_path: str, start: float, end: float, crop: Optional[Tuple[int, int, int, int]]) -> None:
    t = max(0.0, end - start)
    filters_v: List[str] = []
    if crop is not None:
        x, y, w, h = crop
        filters_v.append(f"crop={w}:{h}:{x}:{y}")
    filters_v.append("scale=720:-2")
    vf = ",".join(filters_v)

    # Audio cleanup: highpass, lowpass, denoise, gate, compressor
    af = "highpass=f=200,lowpass=f=7000,afftdn=nf=-28,agate=threshold=0.02:ratio=2:attack=5:release=200,acompressor=threshold=-18dB:ratio=4:attack=5:release=50"

    cmd = [
        "ffmpeg", "-y", "-ss", f"{start:.3f}", "-t", f"{t:.3f}", "-i", src_path,
        "-vf", vf,
        "-af", af,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        out_path,
    ]
    run_cmd(cmd)


def get_video_dimensions(video_path: str) -> Tuple[int, int, float]:
    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    return w, h, fps


def process_single_video(src_path: str, job_dir: str, idx: int) -> List[str]:
    base = os.path.splitext(os.path.basename(src_path))[0]
    tmp_dir = os.path.join(job_dir, f"tmp_{idx}")
    os.makedirs(tmp_dir, exist_ok=True)

    pcm_path = os.path.join(tmp_dir, "audio.s16le")
    extract_wav_for_vad(src_path, pcm_path)
    pcm = read_pcm(pcm_path)

    segments = vad_segments(pcm)
    if not segments:
        return []

    frame_w, frame_h, fps = get_video_dimensions(src_path)

    out_paths: List[str] = []
    for cidx, seg in enumerate(segments, start=1):
        # Sample frames at 1 fps within segment for face detection
        times = np.linspace(seg.start, seg.end, num=max(2, int(seg.duration)), endpoint=False).tolist()
        faces = detect_faces_on_frames(src_path, times, (frame_w, frame_h))
        crop = robust_crop_from_faces(faces, (frame_w, frame_h))

        clip_name = f"{base}_clip_{cidx:02d}.mp4"
        clip_path = os.path.join(job_dir, clip_name)
        ffmpeg_make_clip(src_path, clip_path, seg.start, seg.end, crop)
        out_paths.append(clip_path)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return out_paths


def zip_results(job_dir: str, zip_name: str = "clips.zip") -> str:
    zip_path = os.path.join(job_dir, zip_name)
    if os.path.exists(zip_path):
        os.remove(zip_path)
    staging = os.path.join(job_dir, "_zip_staging")
    if os.path.isdir(staging):
        shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging, exist_ok=True)
    for f in os.listdir(job_dir):
        if f.lower().endswith(".mp4"):
            shutil.copy2(os.path.join(job_dir, f), os.path.join(staging, f))
    shutil.make_archive(zip_path[:-4], 'zip', staging)
    shutil.rmtree(staging, ignore_errors=True)
    return zip_path


def process_job(job_id: str, job_dir: str, local_paths: List[str], urls: List[str], job_manager) -> None:
    try:
        job_manager.set_state(job_id, "running", "Downloading videos" if urls else "Processing")
        inputs: List[str] = []
        inputs.extend(local_paths)

        # Download URLs
        dl_dir = os.path.join(job_dir, "downloads")
        if urls:
            os.makedirs(dl_dir, exist_ok=True)
            for u in urls:
                src = download_youtube(u, dl_dir)
                if src:
                    inputs.append(src)

        if not inputs:
            job_manager.set_state(job_id, "failed", "No valid inputs")
            return

        job_manager.set_state(job_id, "running", "Analyzing and generating clips")
        produced: List[str] = []
        for i, src in enumerate(inputs):
            out_paths = process_single_video(src, job_dir, i)
            for p in out_paths:
                job_manager.add_clip(job_id, p)
                produced.append(p)
            job_manager.inc_processed(job_id)

        # Keep only video files in zip
        for f in os.listdir(job_dir):
            if not f.endswith('.mp4'):
                continue
        zip_results(job_dir)

        job_manager.set_state(job_id, "finished", f"Generated {len(produced)} clips")
    except subprocess.CalledProcessError as e:
        job_manager.set_state(job_id, "failed", f"Processing failed: {e}")
    except Exception as e:
        job_manager.set_state(job_id, "failed", f"Error: {e}")