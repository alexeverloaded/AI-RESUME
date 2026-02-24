from __future__ import annotations

import io
from pathlib import Path

from flask import Flask, render_template, request

from analyzer import ResumeAnalyzer

app = Flask(__name__)
analyzer = ResumeAnalyzer(use_bert=False)


def extract_text_from_file(file_name: str, file_bytes: bytes) -> str:
    suffix = Path(file_name).suffix.lower()

    if suffix == ".txt":
        return file_bytes.decode("utf-8", errors="ignore")

    if suffix == ".pdf":
        try:
            from PyPDF2 import PdfReader

            reader = PdfReader(io.BytesIO(file_bytes))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            return ""

    return ""


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None

    if request.method == "POST":
        file = request.files.get("resume")

        if not file or not file.filename:
            error = "Please upload a resume file (.txt or .pdf)."
        else:
            content = extract_text_from_file(file.filename, file.read())
            if not content.strip():
                error = "Could not extract resume text. Please upload a valid .txt/.pdf file."
            else:
                result = analyzer.analyze(content)

    return render_template("index.html", result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
