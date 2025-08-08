import json
import os
import time
from typing import Any, Dict, Optional


class JobManager:
    def __init__(self, data_root: str) -> None:
        self.data_root = data_root
        os.makedirs(self.data_root, exist_ok=True)

    def get_job_dir(self, job_id: str) -> str:
        return os.path.join(self.data_root, job_id)

    def create_job_dir(self, job_id: str) -> str:
        job_dir = self.get_job_dir(job_id)
        os.makedirs(job_dir, exist_ok=True)
        return job_dir

    def _status_path(self, job_id: str) -> str:
        return os.path.join(self.get_job_dir(job_id), "status.json")

    def init_status(self, job_id: str, total_inputs: int) -> None:
        status = {
            "job_id": job_id,
            "state": "queued",
            "created_at": int(time.time()),
            "updated_at": int(time.time()),
            "total_inputs": total_inputs,
            "processed_inputs": 0,
            "clips": [],
            "message": "Queued",
        }
        self.write_status(job_id, status)

    def write_status(self, job_id: str, status: Dict[str, Any]) -> None:
        status["updated_at"] = int(time.time())
        with open(self._status_path(job_id), "w") as f:
            json.dump(status, f, indent=2)

    def read_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        path = self._status_path(job_id)
        if not os.path.isfile(path):
            return None
        with open(path) as f:
            return json.load(f)

    def set_state(self, job_id: str, state: str, message: str = "") -> None:
        status = self.read_status(job_id) or {}
        status["state"] = state
        if message:
            status["message"] = message
        self.write_status(job_id, status)

    def add_clip(self, job_id: str, clip_path: str) -> None:
        status = self.read_status(job_id) or {}
        rel = os.path.basename(clip_path)
        status.setdefault("clips", []).append(rel)
        self.write_status(job_id, status)

    def inc_processed(self, job_id: str) -> None:
        status = self.read_status(job_id) or {}
        status["processed_inputs"] = int(status.get("processed_inputs", 0)) + 1
        self.write_status(job_id, status)