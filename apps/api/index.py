import os

# Vercel has no GPU, ffmpeg or disk: use the hosted-API providers by default.
os.environ.setdefault("CLOUD_MODE", "true")

from voxmind.lite import app  # noqa: E402,F401  (Vercel serves this ASGI app)
