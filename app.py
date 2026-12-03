import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory
from groq import Groq

load_dotenv()
app = Flask(__name__)

# .strip() removes accidental spaces / new lines pasted with the key
API_KEY = os.environ["GROQ_API_KEY"].strip().strip('"').strip("'")
client = Groq(api_key=API_KEY)

HALLUCINATIONS = {"thank you.", "thanks for watching!", "thank you", "you", "bye.", "."}
ALLOWED_MODELS = {"whisper-large-v3-turbo", "whisper-large-v3"}

@app.route("/")
def index():
    return send_from_directory("templates", "index.html")

@app.route("/health")
def health():
    """Open /health in the browser to see why Groq can't be reached (remove later)."""
    info = {
        "key_present": bool(API_KEY),
        "key_starts_with_gsk": API_KEY.startswith("gsk_"),
        "key_length": len(API_KEY),
    }
    try:
        client.models.list()
        info["groq"] = "ok"
    except Exception as e:
        info["groq"] = "failed"
        info["error"] = str(e)
        info["cause"] = repr(getattr(e, "__cause__", None))
    return jsonify(info)

@app.route("/transcribe", methods=["POST"])
def transcribe():
    f = request.files.get("audio")
    if not f:
        return jsonify(error="no audio"), 400
    data = f.read()
    if len(data) < 1000:
        return jsonify(text="")

    model = request.form.get("model", "whisper-large-v3-turbo")
    if model not in ALLOWED_MODELS:
        model = "whisper-large-v3-turbo"
    prompt = request.form.get("prompt", "").strip()[-220:]

    try:
        kwargs = dict(
            file=(f.filename or "chunk.wav", data),
            model=model,
            language="en",
            temperature=0,
            response_format="text",
        )
        if prompt:
            kwargs["prompt"] = prompt
        text = client.audio.transcriptions.create(**kwargs).strip()

        low = text.lower()
        if low in HALLUCINATIONS or (prompt and len(low) > 3 and low in prompt.lower()):
            text = ""
        print(f"[ok] {model} {len(data)//1024} KB -> {text!r}")
        return jsonify(text=text)
    except Exception as e:
        msg = str(e)
        print("[error]", msg, "| cause:", repr(getattr(e, "__cause__", None)))
        code = 429 if ("429" in msg or "rate" in msg.lower()) else 500
        return jsonify(error=msg), code

if __name__ == "__main__":
    app.run(debug=True, port=5000)
