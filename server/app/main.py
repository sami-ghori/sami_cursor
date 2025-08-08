import os
import shutil
import uuid
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .job_manager import JobManager
from .processing import process_job

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(BASE_DIR, "data", "jobs")
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

os.makedirs(DATA_DIR, exist_ok=True)

app = FastAPI(title="Face-Only Clip Maker")

job_manager = JobManager(DATA_DIR)

# Root serves UI
from fastapi.responses import HTMLResponse

@app.get("/", response_class=HTMLResponse)
async def root():
    if not os.path.isfile(os.path.join(STATIC_DIR, "index.html")):
        return HTMLResponse("<h1>Server running</h1>")
    with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.post("/api/jobs")
async def create_job(
    background_tasks: BackgroundTasks,
    videos: Optional[List[UploadFile]] = File(default=None),
    urls: Optional[str] = Form(default=None),
):
    job_id = str(uuid.uuid4())
    job_dir = job_manager.create_job_dir(job_id)

    input_paths: List[str] = []

    # Save uploaded files (if any)
    if videos:
        for f in videos:
            dest_path = os.path.join(job_dir, f.filename)
            with open(dest_path, "wb") as out:
                shutil.copyfileobj(f.file, out)
            input_paths.append(dest_path)

    # Parse URLs (if any)
    url_list: List[str] = []
    if urls:
        # Accept JSON array or newline-separated
        urls_stripped = urls.strip()
        if urls_stripped.startswith("["):
            try:
                import json
                url_list = [u for u in json.loads(urls_stripped) if isinstance(u, str) and u.strip()]
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid JSON for urls")
        else:
            url_list = [u.strip() for u in urls_stripped.splitlines() if u.strip()]

    if not input_paths and not url_list:
        raise HTTPException(status_code=400, detail="Provide at least one video or URL")

    job_manager.init_status(job_id, total_inputs=len(input_paths) + len(url_list))

    background_tasks.add_task(process_job, job_id, job_dir, input_paths, url_list, job_manager)

    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    status = job_manager.read_status(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="Job not found")
    return status


@app.get("/api/jobs/{job_id}/download")
async def download_zip(job_id: str):
    job_dir = job_manager.get_job_dir(job_id)
    if not os.path.isdir(job_dir):
        raise HTTPException(status_code=404, detail="Job not found")
    zip_path = os.path.join(job_dir, "clips.zip")
    if not os.path.isfile(zip_path):
        raise HTTPException(status_code=404, detail="Result ZIP not ready")
    return FileResponse(zip_path, media_type="application/zip", filename=f"{job_id}_clips.zip")