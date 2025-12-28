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
        self.start_event = threading.Event() # Wait for queue
        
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
            "error": self.error,
            "queue_position": "Running" if self.start_event.is_set() else "Queued"
        }

class JobManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(JobManager, cls).__new__(cls)
            cls._instance.jobs: Dict[str, Job] = {}
            cls._instance.queue = [] # Job Queue
            cls._instance.current_job_id = None
            cls._instance.worker_thread = threading.Thread(target=cls._instance._process_queue, daemon=True)
            cls._instance.worker_thread.start()
        return cls._instance

    def create_job(self, job_type: str, details: str) -> Job:
        job = Job(job_type, details)
        self.jobs[job.id] = job
        self.queue.append(job.id)
        job.message = "Queued..."
        return job

    def _process_queue(self):
        """Background worker to process jobs sequentially."""
        while True:
            # Check if we have a running job
            if self.current_job_id:
                current_job = self.jobs.get(self.current_job_id)
                # If job finished/failed/stopped, clear slot
                if current_job and current_job.status in ['completed', 'failed', 'stopped']:
                    self.current_job_id = None
                else:
                    # Job is still running, wait
                    time.sleep(1)
                    continue
            
            # No running job, check queue
            if self.queue:
                next_job_id = self.queue.pop(0)
                self.current_job_id = next_job_id
                job = self.jobs.get(next_job_id)
                if job:
                    print(f"JobManager: Starting job {job.id}")
                    job.start_event.set() # Allow thread to proceed
            
            time.sleep(1)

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
