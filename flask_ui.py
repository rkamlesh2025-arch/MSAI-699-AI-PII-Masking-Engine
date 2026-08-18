import os
import re
from typing import Optional

from flask import Flask, render_template_string, request, redirect, url_for

from improved_model import process_text

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

HTML_TEMPLATE = """
<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\">
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
  <title>PII Masking Console</title>
  <style>
    :root {
      --bg: #eef4fb;
      --panel: #ffffff;
      --panel-alt: #f8fafc;
      --border: #d9e2ec;
      --primary: #1d4ed8;
      --primary-deep: #0f172a;
      --muted: #64748b;
      --text: #1f2937;
      --success: #0f766e;
      --danger: #b91c1c;
      --shadow: 0 18px 45px rgba(15, 23, 42, 0.08);
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      font-family: Inter, "Segoe UI", sans-serif;
      background: linear-gradient(180deg, #f7f9fc 0%, var(--bg) 100%);
      color: var(--text);
      line-height: 1.5;
    }

    .app-shell {
      max-width: 1100px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }

    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      margin-bottom: 1.5rem;
      padding: 1.25rem 1.5rem;
      background: linear-gradient(135deg, #0f172a, #1e293b);
      color: #fff;
      border-radius: 18px;
      box-shadow: var(--shadow);
    }

    .eyebrow {
      display: inline-flex;
      align-items: center;
      padding: 0.35rem 0.7rem;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.18);
      font-size: 0.72rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      font-weight: 700;
    }

    h1 {
      margin: 0.5rem 0 0;
      font-size: clamp(1.8rem, 2vw, 2.6rem);
      letter-spacing: -0.04em;
    }

    .status-pill {
      background: rgba(96, 165, 250, 0.12);
      border: 1px solid rgba(191, 219, 254, 0.5);
      color: #e0f2fe;
      padding: 0.55rem 0.9rem;
      border-radius: 999px;
      font-weight: 600;
      white-space: nowrap;
    }

    .form-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 1rem;
      margin-bottom: 1rem;
    }

    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 1.2rem 1.2rem 1.1rem;
      box-shadow: var(--shadow);
    }

    .card h2 {
      margin: 0 0 0.75rem;
      font-size: 1rem;
      letter-spacing: 0.02em;
    }

    label {
      display: block;
      font-size: 0.83rem;
      font-weight: 700;
      color: var(--muted);
      margin-bottom: 0.45rem;
      letter-spacing: 0.02em;
    }

    textarea, select, input[type=text], input[type=file], input[type=number] {
      width: 100%;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--text);
      padding: 0.8rem 0.9rem;
      font: inherit;
      transition: border-color 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
    }

    textarea:focus, select:focus, input:focus {
      outline: none;
      border-color: rgba(37, 99, 235, 0.7);
      box-shadow: 0 0 0 4px rgba(96, 165, 250, 0.15);
      background: #fff;
    }

    textarea {
      min-height: 220px;
      resize: vertical;
      line-height: 1.6;
    }

    textarea[readonly] {
      background: #eef2ff;
      border-style: dashed;
      color: #334155;
      cursor: not-allowed;
    }

    .file-info {
      display: flex;
      align-items: center;
      gap: 0.75rem;
      margin-top: 0.85rem;
      padding: 0.8rem 0.9rem;
      border-radius: 10px;
      background: #f0fdf4;
      border: 1px solid #bbf7d0;
      color: #166534;
      font-weight: 600;
    }

    .file-info .file-dot {
      width: 12px;
      height: 12px;
      border-radius: 50%;
      background: var(--success);
      box-shadow: 0 0 0 4px rgba(16, 185, 129, 0.12);
    }

    .action-row {
      display: flex;
      justify-content: flex-end;
      margin-top: 1rem;
    }

    button[type=submit] {
      border: 0;
      background: linear-gradient(135deg, var(--primary), #2563eb);
      color: #fff;
      font: inherit;
      font-weight: 700;
      padding: 0.8rem 1.4rem;
      border-radius: 12px;
      cursor: pointer;
      box-shadow: 0 10px 24px rgba(37, 99, 235, 0.22);
      transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    button[type=submit]:hover {
      transform: translateY(-1px);
      box-shadow: 0 14px 28px rgba(37, 99, 235, 0.25);
    }

    .result-block {
      margin-top: 1.5rem;
    }

    pre {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      background: #0f172a;
      color: #e2e8f0;
      padding: 1rem 1.1rem;
      border-radius: 14px;
      border: 1px solid rgba(148, 163, 184, 0.25);
      font-size: 0.92rem;
    }

    .error-card {
      border-color: rgba(185, 28, 28, 0.36);
      background: #fff7f7;
    }

    .error-card pre {
      background: #fff;
      color: #7f1d1d;
      border-color: rgba(239, 68, 68, 0.2);
    }

    @media (max-width: 640px) {
      .topbar { flex-direction: column; align-items: flex-start; }
    }
  </style>
</head>
<body>
  <div class=\"app-shell\">
    <div class=\"topbar\">
      <div>
        <span class=\"eyebrow\">Enterprise Security</span>
        <h1>PII Masking Console</h1>
      </div>
      <div class=\"status-pill\">Secure processing</div>
    </div>

    <form method=\"post\" action=\"{{ url_for('process') }}\" enctype=\"multipart/form-data\">
      <div class=\"form-grid\">
        <div class=\"card\">
          <label for=\"input_type\">Input type</label>
          <select name=\"input_type\" id=\"input_type\" onchange=\"toggleInputMode(this.value)\">
            <option value=\"text\" {% if input_type == 'text' %}selected{% endif %}>User text</option>
            <option value=\"pdf\" {% if input_type == 'pdf' %}selected{% endif %}>PDF file</option>
          </select>
        </div>

        <div class=\"card\">
          <label for=\"confidence_threshold\">Confidence threshold</label>
          <input type=\"number\" step=\"0.01\" min=\"0.0\" max=\"1.0\" name=\"confidence_threshold\" id=\"confidence_threshold\" value=\"{{ confidence_threshold if confidence_threshold is not none else '0.90' }}\">
        </div>
      </div>

      <div class=\"card\">
        <label for=\"text_input\">Input text</label>
        <textarea name=\"text_input\" id=\"text_input\" rows=\"12\" placeholder=\"Paste simple text or JSON here\" {% if input_type == 'pdf' %}readonly{% endif %}>{{ text_value or '' }}</textarea>
      </div>

      <div class=\"card\" id=\"pdf-section\" {% if input_type != 'pdf' %}style=\"display:none;\"{% endif %}>
        <label for=\"pdf_file\">Select PDF file</label>
        <input type=\"file\" name=\"pdf_file\" id=\"pdf_file\" accept=\".pdf\">
        {% if selected_pdf_name %}
          <div class=\"file-info\">
            <span class=\"file-dot\"></span>
            <span>Selected PDF: {{ selected_pdf_name }}</span>
          </div>
          <input type=\"hidden\" name=\"selected_pdf_name\" value=\"{{ selected_pdf_name }}\">
        {% endif %}
      </div>

      <div class=\"action-row\">
        <button type=\"submit\">Process</button>
      </div>
    </form>

    {% if result %}
    <div class=\"card result-block\">
      <h2>Masked Output</h2>
      <pre>{{ result }}</pre>
    </div>
    {% endif %}

    {% if error %}
    <div class=\"card result-block error-card\">
      <h2>Error</h2>
      <pre>{{ error }}</pre>
    </div>
    {% endif %}
  </div>

  <script>
    function toggleInputMode(mode) {
      const pdfSection = document.getElementById('pdf-section');
      const textInput = document.getElementById('text_input');
      const isPdfMode = mode === 'pdf';
      pdfSection.style.display = isPdfMode ? 'block' : 'none';
      textInput.readOnly = isPdfMode;
      if (isPdfMode && !textInput.value.trim()) {
        textInput.placeholder = 'PDF content will appear here after upload and processing.';
      }
    }

    document.addEventListener('DOMContentLoaded', function () {
      const inputType = document.getElementById('input_type');
      if (inputType) {
        toggleInputMode(inputType.value);
      }
    });
  </script>
</body>
</html>
"""


def extract_text_from_pdf(pdf_path: str) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency fallback
        raise RuntimeError("pypdf is required to read PDF files") from exc

    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(page for page in pages if page).strip()


@app.route("/", methods=["GET"])
def index() -> str:
    return render_template_string(
        HTML_TEMPLATE,
        result=None,
        error=None,
        text_value="",
        input_type="text",
        confidence_threshold=0.90,
        selected_pdf_name="",
    )


@app.route("/process", methods=["POST"])
def process() -> str:
    input_type = request.form.get("input_type", "text")
    confidence_threshold = float(request.form.get("confidence_threshold", 0.90))
    result = None
    error = None
    selected_pdf_name = request.form.get("selected_pdf_name", "")
    source_text = ""

    try:
        if input_type == "pdf":
            pdf_file = request.files.get("pdf_file")
            if pdf_file and pdf_file.filename:
                selected_pdf_name = pdf_file.filename
            if not selected_pdf_name:
                if pdf_file and pdf_file.filename:
                    selected_pdf_name = pdf_file.filename
                raise ValueError("Please choose a PDF file.")

            if pdf_file and pdf_file.filename:
                upload_path = os.path.join("uploads", pdf_file.filename)
                os.makedirs("uploads", exist_ok=True)
                pdf_file.save(upload_path)
                source_text = extract_text_from_pdf(upload_path)
            else:
                source_text = request.form.get("text_input", "")

            if not source_text.strip():
                raise ValueError("The selected PDF did not contain any readable text.")
        else:
            selected_pdf_name = ""
            source_text = request.form.get("text_input", "")
            if not source_text.strip():
                raise ValueError("Please enter some text or JSON.")

            if source_text.strip().startswith("{") or source_text.strip().startswith("["):
                try:
                    import json
                    parsed = json.loads(source_text)
                    source_text = json.dumps(parsed, indent=2)
                except json.JSONDecodeError as exc:
                    raise ValueError("The JSON input could not be parsed.") from exc

        processing_result = process_text(
            raw_text=source_text,
            confidence_threshold=confidence_threshold,
            apply_feature_engineering=True,
        )
        result = processing_result["masked_text"]
    except Exception as exc:  # pragma: no cover - simple UI error handling
        error = str(exc)

    text_value = source_text or request.form.get("text_input", "")
    return render_template_string(
        HTML_TEMPLATE,
        result=result,
        error=error,
        text_value=text_value,
        input_type=input_type,
        confidence_threshold=confidence_threshold,
        selected_pdf_name=selected_pdf_name,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
