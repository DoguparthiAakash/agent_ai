import threading
import uuid
import time
from typing import Dict, Any

class Job:
    def __init__(self, job_type: str, details: str):
        self.id = str(uuid.uuid4())[:8]
        self.type = job_type # 'custom' or 'auto'
        self.details = details # path or topic/url
        self.status = "pending" # pending, running, paused, completed, failed, stopped
        self.progress = 0.0
        self.epoch = 0
        self.loss = 0.0
        self.message = "Initializing..."
        self.error = None
        
        # Control Events
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.pause_event.set() # Set means NOT paused (running)
        
        self.thread = None

    def to_dict(self):
        return {
            "id": self.id,
            "type": self.type,
            "details": self.details,
            "status": self.status,
            "progress": self.progress,
            "epoch": self.epoch,
            "loss": self.loss,
            "message": self.message,
            "error": self.error
        }

class JobManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(JobManager, cls).__new__(cls)
            cls._instance.jobs: Dict[str, Job] = {}
        return cls._instance

    def create_job(self, job_type: str, details: str) -> Job:
        job = Job(job_type, details)
        self.jobs[job.id] = job
        return job

    def get_job(self, job_id: str) -> Job:
        return self.jobs.get(job_id)

    def get_all_jobs(self):
        return [job.to_dict() for job in self.jobs.values()]

    def pause_job(self, job_id: str):
        job = self.jobs.get(job_id)
        if job and job.status == "running":
            job.pause_event.clear() # Clear means PAUSE
            job.status = "paused"
            job.message = "Paused by user"
            return True
        return False

    def resume_job(self, job_id: str):
        job = self.jobs.get(job_id)
        if job and job.status == "paused":
            job.pause_event.set() # Set means RESUME
            job.status = "running"
            job.message = "Resumed"
            return True
        return False

    def terminate_job(self, job_id: str):
        job = self.jobs.get(job_id)
        if job and job.status in ["running", "paused", "pending"]:
            job.stop_event.set()
            # Ensure we unpause so it can hit the stop check
            job.pause_event.set() 
            job.status = "stopped"
            job.message = "Terminated by user"
            return True
        return False

    def cleanup_completed(self):
        """Optional: Remove completed/failed jobs to free memory"""
        # For now, we keep them so user can see history
        pass
