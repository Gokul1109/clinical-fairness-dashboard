import os
from dotenv import load_dotenv


load_dotenv()

# Set this in a local .env file. Do not commit real API keys.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# =========================
# CHANGE MODELS HERE
# =========================

ORCHESTRATOR_MODEL = "qwen/qwen3-32b"
CLINICAL_MODEL = "llama-3.3-70b-versatile"
VALIDATION_MODEL = "qwen/qwen3-32b"
SAFETY_MODEL = "qwen/qwen3-32b"
DATA_MODEL = "llama-3.1-8b-instant"
EVALUATION_MODEL = "qwen/qwen3-32b"

DATASET_NAME = "AGBonnet/augmented-clinical-notes"

TIMEOUT_SECONDS = 180
MAX_RETRIES = 3
TEMPERATURE = 0.1
