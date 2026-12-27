"""Vercel entry point: serves the existing web UI from web_app.py."""

import os

# Vercel's filesystem is read-only except /tmp, so set these before imports.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("NLTK_DATA", "/tmp/nltk_data")
os.makedirs(os.environ["NLTK_DATA"], exist_ok=True)

from web_app import StopwordRequestHandler  # noqa: E402


class handler(StopwordRequestHandler):
    """Vercel looks for a top-level class named `handler`."""