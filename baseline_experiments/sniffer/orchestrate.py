"""Use one free A800 for sequential proxy extraction and Sniffer training."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from colorfp_experiments.data import atomic_json
from .run import read_run, log


class DownloadManager:
    """Retry the resumable downloader after transient network failures."""

    def __init__(self, config_path, log_path, cwd, attempts=6, retry_seconds=60):
        self.config_path, self.log_path, self.cwd = config_path, log_path, cwd
        self.max_attempts, self.retry_seconds = attempts, retry_seconds
        self.attempt = 0
        self.process = None
        self.file = None
        self.next_attempt_at = 0
        self.complete = False

    def tick(self, now):
        if self.complete:
            return
        if self.process is not None:
            code = self.process.poll()
            if code is None:
                return
            self.file.close(); self.file = None; self.process = None
            if code == 0:
                self.complete = True
                log("DOWNLOADS_COMPLETE")
                return
            if self.attempt >= self.max_attempts:
                raise RuntimeError(f"Proxy downloads failed after {self.attempt} attempts; see {self.log_path}")
            self.next_attempt_at = now + self.retry_seconds
            log(f"DOWNLOAD_RETRY attempt={self.attempt+1}/{self.max_attempts} in {self.retry_seconds}s")
        if now < self.next_attempt_at:
            return
        self.attempt += 1
        self.file = self.log_path.open("a")
        try:
            self.process = subprocess.Popen([
                sys.executable, "-B", "-m", "colorfp_experiments.download_models",
                "--config", str(self.config_path), "--workers", "3", "--range-workers", "8"],
                cwd=self.cwd, stdout=self.file, stderr=subprocess.STDOUT)
        except BaseException:
            self.file.close(); self.file = None
            raise
        log(f"DOWNLOAD_START attempt={self.attempt}/{self.max_attempts} PID={self.process.pid}")

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill(); self.process.wait()
        if self.file:
            self.file.close(); self.file = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--timeout-hours", type=float, default=24)
    parser.add_argument("--download-models", action="store_true",
                        help="Own and retry downloads; do not run a separate downloader concurrently")
    parser.add_argument("--download-attempts", type=int, default=6)
    args = parser.parse_args()
    root, manifest, cfg = read_run(args.run_dir)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, TOKENIZERS_PARALLELISM="false")
    pending, completed = list(cfg["models"]), []
    active = None
    logfile = None
    start = time.monotonic()
    last_update = 0
    downloader = None
    if args.download_models:
        if args.download_attempts < 1:
            raise ValueError("download-attempts must be positive")
        # Use the frozen run config rather than a potentially edited protocol.
        download_config = root / "download_config.json"
        atomic_json(download_config, cfg)
        (root / "logs").mkdir(parents=True, exist_ok=True)
        downloader = DownloadManager(download_config, root / "logs/download_models.log",
                                     Path(__file__).resolve().parents[2], args.download_attempts)

    def status(phase, error=None):
        atomic_json(root / "STATUS.json", {"updated_at":datetime.now(timezone.utc).isoformat(),
                    "phase":phase, "run_id":manifest["run_id"], "pending":pending,
                    "completed_proxies":completed, "active":active[0] if active else None,
                    "gpu":args.gpu, "error":error, "metrics_available":phase=="complete",
                    "download_attempt":downloader.attempt if downloader else None,
                    "download_log":str(downloader.log_path) if downloader else None})

    try:
        while pending or active:
            if time.monotonic()-start > args.timeout_hours*3600:
                raise TimeoutError("Model waiting/extraction exceeded configured time limit")
            if downloader:
                downloader.tick(time.monotonic())
            if active and active[1].poll() is not None:
                name, process = active
                logfile.close(); logfile = None; active = None
                if process.returncode:
                    raise RuntimeError(f"Extraction failed: {name}; see logs")
                completed.append(name)
                log(f"PROXY_DONE {name}")
            if not active:
                for name in pending:
                    path = Path(cfg["models"][name]["path"]) / "COLORFP_DOWNLOAD.json"
                    if not path.exists():
                        continue
                    marker = json.loads(path.read_text())
                    if marker["status"] == "failed" and (downloader is None or downloader.complete):
                        raise RuntimeError(f"Download failed: {name}; see download_models.log")
                    if marker["status"] != "complete":
                        continue
                    pending.remove(name)
                    (root / "logs").mkdir(parents=True, exist_ok=True)
                    logfile = (root / "logs" / (name + ".log")).open("a")
                    process = subprocess.Popen([sys.executable, "-B", "-m", "baseline_experiments.sniffer.run",
                              "extract", "--run-dir", str(root), "--model", name], env=env,
                              cwd=Path(__file__).resolve().parents[2], stdout=logfile, stderr=subprocess.STDOUT)
                    active = (name, process)
                    log(f"PROXY_START {name} PID={process.pid}")
                    break
            if time.monotonic()-last_update >= 60:
                phase = "extracting" if active else "waiting_for_proxy_weights"
                status(phase); log(f"STATUS {phase} pending={pending} completed={completed}")
                last_update = time.monotonic()
            if pending or active:
                time.sleep(5)
        status("training")
        subprocess.run([sys.executable, "-B", "-m", "baseline_experiments.sniffer.run", "train",
                        "--run-dir", str(root)], env=env, cwd=Path(__file__).resolve().parents[2], check=True)
        status("complete")
    except BaseException as exc:
        status("failed", str(exc)); raise
    finally:
        if active and active[1].poll() is None:
            active[1].terminate()
            try:
                active[1].wait(timeout=30)
            except subprocess.TimeoutExpired:
                active[1].kill()
        if logfile:
            logfile.close()
        if downloader:
            downloader.close()


if __name__ == "__main__":
    main()
