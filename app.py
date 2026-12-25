import array, base64, hmac, io, json, os, sys, threading, time, uuid, wave

import requests
from flask import Flask, Response, jsonify, request

API_KEY = os.environ["GEMINI_API_KEY"]
TOKEN = os.environ["DEVICE_TOKEN"]
CHAT_MODEL = os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite")
TTS_MODEL = os.getenv("TTS_MODEL", "gemini-3.8-flash-lite-tts")
VOICE = os.getenv("VOICE", "Kore")
RATE = int(os.getenv("REPLY_RATE", "16000"))
BASE = "https://generativelanguage.googleapis.com/v1beta"

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 200_000
replies, lock = {}, threading.Lock()


def authorized():
    return hmac.compare_digest(
        request.headers.get("X-Device-Token", "").encode(), TOKEN.encode())


def gemini(url, body):
    for attempt in range(3):
        r = requests.post(url, json=body,
                          headers={"x-goog-api-key": API_KEY}, timeout=25)
        if r.status_code not in (500, 503) or attempt == 2:
            break
        time.sleep(2 ** attempt)
    if not r.ok:
        app.logger.error("Gemini %s: %s", r.status_code, r.text[:500])
        r.raise_for_status()
    return r.json()


def samples_from(raw):
    a = array.array("h", raw[: len(raw) // 2 * 2])
    if sys.byteorder == "big":
        a.byteswap()
    return a


def make_wav(samples, rate):
    a = array.array("h", samples)
    if sys.byteorder == "big":
        a.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(a.tobytes())
    return out.getvalue()


def clean_recording(data):
    with wave.open(io.BytesIO(data)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 1:
            raise ValueError("expected 8-bit mono WAV")
        rate, pcm = w.getframerate(), w.readframes(w.getnframes())
    if not pcm:
        raise ValueError("empty recording")
    mean = sum(pcm) / len(pcm)
    peak = max(abs(b - mean) for b in pcm) or 1
    gain = min(28000 / peak, 1000)
    return make_wav((int((b - mean) * gain) for b in pcm), rate)


def understand(wav):
    prompt = (
        "Transcribe this audio, then answer it in the language spoken, "
        "in at most two short sentences of plain text. "
        'Return JSON: {"transcript":"","reply":""}. '
        "If there is no clear speech, ask the user to repeat."
    )
    body = {
        "contents": [{"parts": [
            {"text": prompt},
            {"inlineData": {"mimeType": "audio/wav",
                            "data": base64.b64encode(wav).decode()}},
        ]}],
        "generationConfig": {"responseMimeType": "application/json"},
    }
    j = gemini(f"{BASE}/models/{CHAT_MODEL}:generateContent", body)
    parts = j["candidates"][0]["content"]["parts"]
    return json.loads("".join(
        p.get("text", "") for p in parts if not p.get("thought")))


def speak(text):
    body = {
        "model": TTS_MODEL,
        "input": [{"type": "user_input",
                   "content": [{"type": "text", "text": text}]}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": VOICE}]},
    }
    j = gemini(f"{BASE}/interactions", body)
    blocks = [c for s in j.get("steps", []) if s.get("type") == "model_output"
              for c in s.get("content", []) if c.get("type") == "audio"]
    data = base64.b64decode(blocks[-1]["data"])
    src_rate = 24000
    if data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data)) as w:
            src_rate, data = w.getframerate(), w.readframes(w.getnframes())
    src = samples_from(data)
    n = len(src) * RATE // src_rate
    out = array.array("h", bytes(2 * n))
    for i in range(n):  # linear resampling
        pos = i * src_rate / RATE
        k = int(pos)
        nxt = src[min(k + 1, len(src) - 1)]
        out[i] = int(src[k] + (nxt - src[k]) * (pos - k))
    return make_wav(out, RATE)


@app.get("/health")
def health():
    return "ok"


@app.post("/ask")
def ask():
    if not authorized():
        return jsonify(error="unauthorized"), 401
    try:
        recording = clean_recording(request.get_data())
    except (ValueError, wave.Error, EOFError) as e:
        return jsonify(error=str(e)), 400
    try:
        result = understand(recording)
        audio = speak(result["reply"][:400])
    except requests.HTTPError as e:
        code = e.response.status_code
        return jsonify(error=f"gemini {code}"), 429 if code == 429 else 502
    except (requests.RequestException, KeyError, IndexError, TypeError,
            ValueError) as e:
        app.logger.exception("pipeline failed")
        return jsonify(error=type(e).__name__), 502
    rid = uuid.uuid4().hex
    with lock:
        now = time.time()
        for k in [k for k, v in replies.items() if now - v[0] > 300]:
            del replies[k]
        replies[rid] = (now, audio)
    app.logger.warning("heard=%r reply=%r", result.get("transcript"),
                       result["reply"])
    return jsonify(id=rid)


@app.get("/reply.wav")
def reply_wav():
    if not authorized():
        return jsonify(error="unauthorized"), 401
    with lock:
        item = replies.get(request.args.get("id", ""))
    if not item:
        return jsonify(error="not found"), 404
    return Response(item[1], mimetype="audio/wav",
                    headers={"Content-Length": str(len(item[1])),
                             "Cache-Control": "no-store"})
