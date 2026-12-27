"""
web_app.py
----------
Lightweight web-based UI server for the Stopword Removal Tool.
Uses Python's built-in http.server + preprocessing.py (no extra web framework required).
"""

import argparse
import base64
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import tempfile
import webbrowser

import matplotlib

# Use non-interactive backend so charts render safely in web requests
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from preprocessing import (  # noqa: E402
    clean_text,
    lemmatize_tokens,
    load_stopwords,
    remove_stopwords,
    run_naive_bayes_evaluation,
    stem_tokens,
    tokenize,
)

INDEX_HTML_PATH = Path(__file__).resolve().parent / "templates" / "index.html"


def generate_frequency_chart_base64(
    top_before: list[tuple[str, int]], top_after: list[tuple[str, int]]
) -> str:
    """Render a side-by-side Top-10 frequency bar chart and return it as a base64 PNG."""
    if not top_before and not top_after:
        return ""

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.patch.set_facecolor("#ffffff")

    if top_before:
        words_b, counts_b = zip(*top_before)
        axes[0].barh(list(reversed(words_b)), list(reversed(counts_b)), color="#2563eb")
    axes[0].set_title("Top 10 Words (Before Removal)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Frequency")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    if top_after:
        words_a, counts_a = zip(*top_after)
        axes[1].barh(list(reversed(words_a)), list(reversed(counts_a)), color="#16a34a")
    axes[1].set_title("Top 10 Words (After Removal)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Frequency")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=140)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def process_text_payload(payload: dict) -> dict:
    """Run the full NLP preprocessing pipeline for a JSON API request."""
    raw_text = str(payload.get("text", "")).strip()
    language = str(payload.get("language", "english")).lower()
    if language not in ("english", "urdu"):
        language = "english"

    custom_raw = str(payload.get("custom_stopwords", "")).strip()
    custom_list = [w.strip() for w in custom_raw.split(",") if w.strip()] if custom_raw else None

    norm_mode = str(payload.get("norm_mode", "lemmatize")).lower()
    if norm_mode not in ("none", "stem", "lemmatize", "both"):
        norm_mode = "lemmatize"

    if not raw_text:
        return {"error": "Please enter some text or upload a .txt file."}

    cleaned = clean_text(raw_text, language=language)
    tokens_before = tokenize(cleaned)
    stop_set = load_stopwords(language=language, custom_stopwords=custom_list)
    tokens_after, removed_list = remove_stopwords(tokens_before, stop_set)

    stemmed_tokens = None
    lemmatized_tokens = None
    if language == "english":
        if norm_mode in ("stem", "both"):
            stemmed_tokens = stem_tokens(tokens_after)
        if norm_mode in ("lemmatize", "both"):
            lemmatized_tokens = lemmatize_tokens(tokens_after)

    total_before = len(tokens_before)
    total_after = len(tokens_after)
    removed_count = len(removed_list)
    reduction_pct = round((removed_count / total_before * 100.0), 2) if total_before > 0 else 0.0

    top_before = Counter(tokens_before).most_common(10)
    top_after = Counter(tokens_after).most_common(10)
    chart_b64 = generate_frequency_chart_base64(top_before, top_after)

    return {
        "original_text": raw_text,
        "cleaned_text": " ".join(tokens_after),
        "stemmed_text": " ".join(stemmed_tokens) if stemmed_tokens is not None else None,
        "lemmatized_text": " ".join(lemmatized_tokens) if lemmatized_tokens is not None else None,
        "removed_stopwords": removed_list,
        "stats": {
            "total_before": total_before,
            "total_after": total_after,
            "removed_count": removed_count,
            "reduction_pct": reduction_pct,
            "top_before": top_before,
            "top_after": top_after,
        },
        "chart_base64": chart_b64,
    }


def evaluate_payload(payload: dict) -> dict:
    """Run Naive Bayes evaluation using either the built-in sample or uploaded dataset."""
    dataset_content = payload.get("dataset_content")
    dataset_name = str(payload.get("dataset_name") or "dataset.csv")

    if dataset_content:
        suffix = Path(dataset_name).suffix or ".csv"
        with tempfile.NamedTemporaryFile(mode="w", suffix=suffix, encoding="utf-8", delete=True) as tmp:
            tmp.write(str(dataset_content))
            tmp.flush()
            return run_naive_bayes_evaluation(tmp.name)

    return run_naive_bayes_evaluation(None)


class StopwordRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the web UI and JSON API endpoints."""

    def _send_json(self, status_code: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            if not INDEX_HTML_PATH.exists():
                self.send_error(404, "templates/index.html not found")
                return
            html_bytes = INDEX_HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if self.path == "/api/health":
            self._send_json(200, {"status": "ok"})
            return

        self.send_error(404, "Not Found")

    def do_POST(self) -> None:  # noqa: N802
        try:
            payload = self._read_json_body()
            if self.path == "/api/process":
                result = process_text_payload(payload)
                status = 400 if "error" in result else 200
                self._send_json(status, result)
                return

            if self.path == "/api/evaluate":
                result = evaluate_payload(payload)
                self._send_json(200, result)
                return

            self.send_error(404, "Not Found")
        except Exception as exc:  # pragma: no cover - runtime safety
            self._send_json(500, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:
        # Keep console output clean
        return


def main() -> None:
    """Start the local web server and optionally open the browser."""
    parser = argparse.ArgumentParser(description="Stopword Removal Tool Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), StopwordRequestHandler)
    url = f"http://{args.host}:{args.port}"
    print("=" * 55)
    print("  STOPWORD REMOVAL TOOL — WEB UI")
    print("=" * 55)
    print(f"Server running at: {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    main()

