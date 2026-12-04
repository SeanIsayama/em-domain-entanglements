"""Portable paths; no credentials are bundled."""
import os
from pathlib import Path

def study_root():
    return Path(os.environ.get('SPAR_STUDY_ROOT', Path(__file__).resolve().parents[2])).expanduser().resolve()

def env_file():
    return Path(os.environ.get('SPAR_ENV_FILE', study_root()/'.env')).expanduser()
