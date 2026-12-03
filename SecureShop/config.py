"""Central configuration for SecureShop.

Secrets and machine-specific paths are read from environment variables.
For convenience they can also be placed in a `.env` file next to this module
(see `.env.example`). Real environment variables take precedence over `.env`.
"""
import logging
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE per line) so no extra dependency is needed."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")

# --- Model ---------------------------------------------------------------
MODEL_PATH = os.environ.get(
    "SECURESHOP_MODEL_PATH", str(BASE_DIR / "models" / "ssal_model_x_5_1.h5")
)
THRESHOLD = float(os.environ.get("SECURESHOP_THRESHOLD", "0.7"))
SEQ_LENGTH = 10          # frames per model input sequence (sampled at ~1 fps)
FRAME_SIZE = (128, 128)  # (width, height) the model was trained on

# --- Files ---------------------------------------------------------------
OUTPUT_DIRECTORY = BASE_DIR / "detected_videos"
DISPLAY_VIDEO_PATH = BASE_DIR / "display.mp4"
UPLOAD_LOG = BASE_DIR / "_upload_performance_log.txt"
CCTV_LOG = BASE_DIR / "performance_log.txt"

# --- Email alerts --------------------------------------------------------
SMTP_SERVER = os.environ.get("SECURESHOP_SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.environ.get("SECURESHOP_SMTP_PORT", "587"))
SMTP_SENDER = os.environ.get("SECURESHOP_SMTP_SENDER", "")
SMTP_PASSWORD = os.environ.get("SECURESHOP_SMTP_PASSWORD", "")
ALERT_RECIPIENT = os.environ.get("SECURESHOP_ALERT_RECIPIENT", "")


def email_configured() -> bool:
    return bool(SMTP_SENDER and SMTP_PASSWORD and ALERT_RECIPIENT)


def get_logger(name: str, logfile: Path = UPLOAD_LOG) -> logging.Logger:
    """Return a logger that writes to `logfile`, attaching the handler only once
    (Streamlit re-runs scripts on every interaction)."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.FileHandler(logfile, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
