"""既存MusicBERTをsubprocessで呼び出すラッパー．"""

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List


class MusicBERTWrapper:
    def __init__(self, repo_root: Path, checkpoint: Path, config: Dict[str, Any]):
        self.repo_root = repo_root.resolve()
        self.checkpoint = checkpoint.resolve()
        self.config = config

    def predict(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not records:
            return {}
        bridge = Path(__file__).resolve().parents[1] / "scripts" / "musicbert_bridge.py"
        with tempfile.TemporaryDirectory(prefix="shamisen-fusion-") as directory:
            input_path = Path(directory) / "input.json"
            output_path = Path(directory) / "output.json"
            input_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            command = [
                str(self.config.get("python", "python")), str(bridge),
                "--musicbert-repo", str(self.repo_root),
                "--checkpoint", str(self.checkpoint),
                "--input", str(input_path),
                "--output", str(output_path),
                "--top-k", str(self.config.get("top_k", 5)),
                "--device", str(self.config.get("device", "auto")),
            ]
            completed = subprocess.run(
                command,
                cwd=self.repo_root,
                check=False,
                capture_output=True,
                text=True,
                timeout=int(self.config.get("timeout_seconds", 600)),
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    "MusicBERT推論に失敗しました\n"
                    f"command: {' '.join(command)}\n"
                    f"stdout: {completed.stdout}\n"
                    f"stderr: {completed.stderr}"
                )
            return json.loads(output_path.read_text(encoding="utf-8"))

