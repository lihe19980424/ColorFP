"""Run one generation worker per A800, then evaluate only complete datasets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .run import read_run, log
from .report import finalize
from .data import atomic_json
from datetime import datetime, timezone

DEFAULT_GPUS = ["0"]


def ready(spec):
    path = Path(spec["path"])
    marker = path / "COLORFP_DOWNLOAD.json"
    if marker.exists():
        try:
            return json.loads(marker.read_text())["status"] == "complete"
        except json.JSONDecodeError:
            return False
    return (path / "config.json").exists() and (
        any(path.glob("*.safetensors")) or any(path.glob("pytorch_model*.bin")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpus", nargs="+", default=DEFAULT_GPUS)
    parser.add_argument("--wait-downloads", action="store_true")
    parser.add_argument("--timeout-hours", type=float, default=24)
    args = parser.parse_args()
    root, _, cfg = read_run(args.run_dir)
    root = root.resolve()
    pending = list(cfg["models"])
    active = {}
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    completed = []
    last_update = 0

    def write_status(phase, error=None):
        atomic_json(root / "STATUS.json", {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "protocol_label": "续写协议复现" if cfg["prompt_mode"] == "prefix" else "原始提示词协议",
            "phase": phase, "pending_models": pending,
            "active_models": [job[0] for job in active.values()],
            "completed_models": completed,
            "full_multiclass_metrics_available": phase == "complete",
            "error": error,
        })

    try:
        while pending or active:
            if time.monotonic() - started > args.timeout_hours * 3600:
                raise TimeoutError("Experiment time limit reached; completed shards can be resumed")
            for gpu, (model_id, process, file) in list(active.items()):
                status = process.poll()
                if status is None:
                    continue
                file.close()
                del active[gpu]
                if status:
                    raise RuntimeError(f"Worker failed: {model_id}; see {logs / (model_id + '.log')}")
                completed.append(model_id)
                log(f"WORKER_DONE {model_id}")
            for gpu in args.gpus:
                if gpu in active:
                    continue
                model_id = next((name for name in pending if ready(cfg["models"][name])), None)
                if model_id is None:
                    continue
                pending.remove(model_id)
                file = (logs / (model_id + ".log")).open("a")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM="false")
                cmd = [sys.executable, "-B", "-m", "colorfp_experiments.run", "generate",
                       "--run-dir", str(root), "--model", model_id,
                       "--batch-size", str(args.batch_size)]
                process = subprocess.Popen(cmd, stdout=file, stderr=subprocess.STDOUT,
                                           env=env, cwd=Path(__file__).resolve().parents[1])
                active[gpu] = (model_id, process, file)
                log(f"WORKER_START {model_id} GPU={gpu} PID={process.pid}")
            if pending and not active and not args.wait_downloads:
                raise RuntimeError(f"Weights unavailable for {pending}; use --wait-downloads or finish downloads")
            if time.monotonic() - last_update >= 60:
                phase = "generating" if active else "waiting_for_weights"
                write_status(phase)
                log(f"STATUS {phase}; completed={completed}; pending={pending}")
                last_update = time.monotonic()
            if pending or active:
                time.sleep(5)
    except BaseException as exc:
        write_status("failed", str(exc))
        raise
    finally:
        for _, process, file in active.values():
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            file.close()
    try:
        for command in ("score", "evaluate"):
            write_status(command)
            subprocess.run([sys.executable, "-B", "-m", "colorfp_experiments.run", command,
                            "--run-dir", str(root)], check=True,
                           cwd=Path(__file__).resolve().parents[1])
        finalize(root)
        write_status("complete")
    except BaseException as exc:
        write_status("failed", str(exc))
        raise
    log(f"EXPERIMENT_COMPLETE {root / 'results/RESULTS.md'}")


if __name__ == "__main__":
    main()
