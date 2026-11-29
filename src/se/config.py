"""Paths and environment settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.getenv("SE_DATA", ROOT / "data"))
AUTHORS_RAW = DATA / "raw" / "cache_data.tar.gz"
AUTHORS = DATA / "authors" / "cache_data"
PROCESSED = DATA / "processed"
RUNS = DATA / "runs"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODELS = Path(os.getenv("OLLAMA_MODELS", "/ollama/models"))
GEN_MODEL = os.getenv("GEN_MODEL", "qwen3:8b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "") or GEN_MODEL
