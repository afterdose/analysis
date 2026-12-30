"""Shared paths and environment variables for the analysis pipeline."""

import os


STATE_ROOT = os.path.abspath(os.path.expanduser(os.getenv("VSAFE_STATE_DIR", "~/.local/state/vsafe")))
DATA_ROOT = os.path.abspath(os.path.expanduser(os.getenv("VSAFE_DATA_DIR", os.path.join(STATE_ROOT, "data"))))
VSAFE_RAW_DIR = os.path.join(DATA_ROOT, "vsafe", "raw")
VSAFE_PROC_DIR = os.path.join(DATA_ROOT, "vsafe", "processed")
VAERS_RAW_DIR = os.path.join(DATA_ROOT, "vaers", "raw")
VAERS_PROC_DIR = os.path.join(DATA_ROOT, "vaers", "processed")
DATASET_NAME = "vsafe-vaers-mzcr"
STAGING_DIR = os.path.join(STATE_ROOT, "release_staging", DATASET_NAME)


def load_project_credentials() -> dict[str, str]:
    return {key: os.environ[key] for key in ("OPENROUTER_API_KEY", "HF_TOKEN") if os.getenv(key)}
