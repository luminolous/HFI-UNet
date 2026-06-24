"""Hessian-Guided Feature Injection U-Net package."""

import os as _os

# Disable Albumentations' import-time network version check. It pinged PyPI on
# every worker spawn / epoch, adding startup latency on remote boxes and
# spamming a UserWarning. Set before albumentations is ever imported.
_os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

__version__ = "0.1.0"
