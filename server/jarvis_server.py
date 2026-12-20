#!/usr/bin/env python3
"""Jarvis brain server (Mac side).

The iPhone app sends each spoken utterance (16 kHz mono WAV) to POST /talk.
The server transcribes it with local whisper.cpp, runs Claude Code on it
(one persistent session) and answers with spoken audio (WAV) plus the text.

Listens only on the Tailscale address. Every request needs the shared token
(header X-Jarvis-Token) stored in token.txt next to this file.

Endpoints
  GET  /ping            -> "ok"
  POST /talk            body: WAV. Header X-Jarvis-Mode: "wake" (default: only act
                        when the text contains "Jarvis", or within the follow-up
                        window after a reply) or "ptt" (always act).
                        -> 204 if ignored; else 200 audio/wav with headers
                           X-Jarvis-Heard and X-Jarvis-Reply (URL-encoded).
  POST /photo           body: JPEG. Optional header X-Jarvis-Ask (URL-encoded
                        question). -> same as /talk.
  POST /reset           start a new Claude session.
"""
import atexit, hmac, http.server, json, os, re, shutil, socket, subprocess, sys, tempfile, threading, time, uuid, urllib.parse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import local_brain

HOME = os.path.expanduser("~")
BASE = os.path.join(HOME, "Jarvis")
SRV = os.path.join(BASE, "server")
WORK = os.path.join(BASE, "work")
LOGS = os.path.join(BASE, "logs")
PHOTOS = os.path.join(BASE, "photos")
for d in (WORK, LOGS, PHOTOS):
    os.makedirs(d, exist_ok=True)

TOKEN = open(os.path.join(SRV, "token.txt")).read().strip()
HOST = os.environ.get("JARVIS_HOST", "100.x.y.z")   # Tailscale IP of this Mac
PORT = int(os.environ.get("JARVIS_PORT", "8765"))
WHISPER = "/opt/homebrew/bin/whisper-cli"
WHISPER_SERVER = "/opt/homebrew/bin/whisper-server"
WHISPER_PORT = 8767
WHISPER_PROMPT = "Hola, Jarvis. ¿Qué hora es?"
MODEL = os.path.join(HOME, ".cache/whisper-cpp/ggml-large-v3-turbo.bin")
CLAUDE = os.environ.get("JARVIS_CLAUDE", "claude")
FOLLOWUP_S = 60          # after a reply, the next utterance needs no wake word
SESSION_FILE = os.path.join(SRV, "session.txt")
LOCK = threading.Lock()  # one Claude turn at a time
state = {"last_reply": 0.0}
JOBS = {}                # id -> {"heard", "reply", "audio"} (reply/audio None while thinking)
CONV = os.path.join(LOGS, "conversacion.jsonl")   # full phone conversation history
ACK = "Vale, dame un momento."


def remember(who, text):
    with open(CONV, "a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%d %H:%M:%S"), "who": who, "text": text},
                           ensure_ascii=False) + "\n")


def history(n=60):
    if not os.path.exists(CONV):
        return []
    return [json.loads(l) for l in open(CONV).read().splitlines()[-n:] if l.strip()]

SYSTEM = (
    "Eres Jarvis y hablas con Guillermo por voz a través de sus cascos o gafas, "
    "con la app Jarvis del iPhone. Tu respuesta se convierte en voz: responde en "
    "español, corto (1-3 frases habladas), sin markdown, listas, tablas, enlaces, "
    "código ni emojis. Ejecuta lo que pida con tus herramientas en este Mac. "
    "Para la hora o la fecha ejecuta siempre `date`; nunca la supongas. "
    "Sigue sus reglas de siempre: nada con efectos dudosos (enviar, comprar, borrar, "
    "publicar) sin confirmar antes. Si te llega una foto, es lo que él está viendo."
)

WAKE = re.compile(r"\b(kairo|cairo|kairos|cairos|kayro|cayro|kairó|jarvis|yarvis|jarvi|járvis|charvis|harvis|garry|gary|jarry|yarbis|jarbis|garvis|harry|chavis|diyar)\b[\s,.:;!¡?¿]*", re.I)
NOISE = {"", "gracias", "gracias.", "¿qué pasa?", "subtítulos realizados por la comunidad de amara.org", "gracias por ver el video", "gracias por ver el vídeo", "adiós", "chau"}


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(os.path.join(LOGS, "server.log"), "a") as f:
        f.write(line + "\n")


def session_id():
    if os.path.exists(SESSION_FILE):
        return open(SESSION_FILE).read().strip(), False
    sid = str(uuid.uuid4())
    open(SESSION_FILE, "w").write(sid)
    return sid, True


# whisper-server keeps the model loaded (~1 s per phrase instead of ~3 s with whisper-cli).
_wsrv = {"proc": None}


_wlock = threading.Lock()


def _whisper_up():
    try:
        socket.create_connection(("127.0.0.1", WHISPER_PORT), timeout=0.5).close()
        return True
    except OSError:
        return False


def start_whisper_server():
    with _wlock:
        return _start_whisper_server()


def _start_whisper_server():
    p = _wsrv["proc"]
    if p and p.poll() is None:
        return True
    if _whisper_up():          # left over from a previous run: reuse it
        return True
    if not os.path.exists(WHISPER_SERVER):
        return False
    _wsrv["proc"] = subprocess.Popen(
        [WHISPER_SERVER, "-m", MODEL, "-l", "es", "-nt", "--host", "127.0.0.1", "--port", str(WHISPER_PORT)],
        stdout=open(os.path.join(LOGS, "whisper-server.log"), "a"), stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            socket.create_connection(("127.0.0.1", WHISPER_PORT), timeout=0.5).close()
            log("whisper-server ready")
            return True
        except OSError:
            if _wsrv["proc"].poll() is not None:
                break
            time.sleep(0.5)
    log("whisper-server failed to start")
    return False


def _stop_whisper_server():
    p = _wsrv["proc"]
    if p and p.poll() is None:
        p.terminate()


atexit.register(_stop_whisper_server)


def _transcribe_server(wav_path):
    out = subprocess.run(
        ["curl", "-s", "--max-time", "60", f"http://127.0.0.1:{WHISPER_PORT}/inference",
         "-F", f"file=@{wav_path}", "-F", "response_format=json", "-F", "language=es",
         "--form-string", f"prompt={WHISPER_PROMPT}"],
        capture_output=True, text=True, timeout=70)
    return json.loads(out.stdout)["text"]


def transcribe(wav_path):
    if start_whisper_server():
        try:
            return " ".join(_transcribe_server(wav_path).split()).strip()
        except Exception as e:
            log("whisper-server error, using cli:", repr(e))
    out = subprocess.run(
        [WHISPER, "-m", MODEL, "-l", "es", "-nt", "-np", "--prompt", WHISPER_PROMPT, "-f", wav_path],
        capture_output=True, text=True, timeout=120)
    return " ".join(out.stdout.split()).strip()


LIMIT = re.compile(r"(usage limit|limit reached|rate.?limit|credit balance|out of (extra )?usage|5-hour limit|weekly limit)", re.I)


def online():
    try:
        socket.create_connection(("api.anthropic.com", 443), timeout=2).close()
        return True
    except OSError:
        return False


def ask_local(prompt, why):
    log("local brain:", why)
    if not local_brain.available():
        return "No tengo internet y el modelo local aún no está instalado."
    try:
        return local_brain.ask(prompt)
    except Exception as e:
        log("local error", repr(e))
        return "Mi cerebro local ha fallado."


def ask_claude(prompt):
    if os.path.exists(os.path.join(SRV, "force-local")):   # touch this file to test or prefer the local brain
        return ask_local(prompt, "forzado")
    if not online():
        return ask_local(prompt, "sin internet")
    sid, new = session_id()
    cmd = [CLAUDE, "-p", prompt, "--output-format", "json",
           "--permission-mode", "auto", "--append-system-prompt", SYSTEM]
    cmd += ["--session-id", sid] if new else ["--resume", sid]
    env = dict(os.environ, JARVIS_APP="1")
    try:
        r = subprocess.run(cmd, cwd=WORK, capture_output=True, text=True, timeout=900, env=env)
    except subprocess.TimeoutExpired:
        return ask_local(prompt, "claude timeout")
    try:
        data = json.loads(r.stdout)
        res = (data.get("result") or "").strip()
        if data.get("is_error") or LIMIT.search(res):
            return ask_local(prompt, "claude error/limit: " + res[:120])
        return res or "Hecho."
    except Exception:
        log("claude error", r.returncode, r.stderr[-500:])
        if new and os.path.exists(SESSION_FILE):
            os.remove(SESSION_FILE)
        if LIMIT.search(r.stdout + r.stderr) or not online():
            return ask_local(prompt, "claude limit/offline")
        return "He tenido un error al procesarlo."


def clean_for_speech(t):
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"https?://\S+", " enlace ", t)
    t = re.sub(r"[`*_#>~|]+", "", t)
    t = re.sub(r"^\s*[-•]\s+", "", t, flags=re.M)
    t = re.sub(r"\s*\n+\s*", ". ", t).replace("..", ".")
    return t.strip()


def speak_wav(text):
    d = tempfile.mkdtemp(prefix="jv")
    wav = os.path.join(d, "r.wav")
    try:
        subprocess.run(["say", "-o", wav, "--data-format=LEI16@22050", text or "Hecho."],
                       check=True, timeout=120)
        return open(wav, "rb").read()
    finally:
        shutil.rmtree(d, ignore_errors=True)


class H(http.server.BaseHTTPRequestHandler):
    server_version = "Jarvis/1"
    timeout = 60   # drop stalled connections instead of blocking a thread forever

    def log_message(self, *a):
        pass

    def _auth(self):
        if not hmac.compare_digest(self.headers.get("X-Jarvis-Token") or "", TOKEN):
            self.send_response(401); self.end_headers(); return False
        return True

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n < 0 or n > 25 * 1024 * 1024:
            raise ValueError("too big")
        return self.rfile.read(n)

    def _reply(self, heard, text):
        audio = speak_wav(clean_for_speech(text))
        state["last_reply"] = time.time()
        self._send_audio(heard, text, audio)

    def _send_audio(self, heard, text, audio, code=200, job=None):
        self.send_response(code)
        if job:
            self.send_header("X-Jarvis-Job", job)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(audio)))
        self.send_header("X-Jarvis-Heard", urllib.parse.quote(heard))
        self.send_header("X-Jarvis-Reply", urllib.parse.quote(text))
        self.end_headers()
        self.wfile.write(audio)

    def do_GET(self):
        if not self._auth():
            return
        if self.path == "/ping":
            self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
        elif self.path == "/history":
            body = json.dumps(history(), ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body)
        elif self.path.startswith("/result/"):
            job = JOBS.get(self.path.split("/")[-1])
            if job is None:
                self.send_response(404); self.end_headers()
            elif job["audio"] is None:
                self.send_response(202); self.end_headers()
            else:
                JOBS.pop(self.path.split("/")[-1], None)
                self._send_audio(job["heard"], job["reply"], job["audio"])
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        if not self._auth():
            return
        try:
            if self.path == "/talk":
                return self._talk()
            if self.path == "/photo":
                return self._photo()
            if self.path == "/reset":
                if os.path.exists(SESSION_FILE):
                    os.remove(SESSION_FILE)
                self.send_response(200); self.end_headers(); return
            self.send_response(404); self.end_headers()
        except Exception as e:
            log("error", repr(e))
            try:
                self.send_response(500); self.end_headers()
            except Exception:
                pass

    def _talk(self):
        body = self._body()
        t0 = time.time()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(body); path = f.name
        try:
            text = transcribe(path)
        finally:
            try:   # keep the last 20 utterances for debugging audio quality
                dbg = os.path.join(LOGS, "audio"); os.makedirs(dbg, exist_ok=True)
                shutil.copy(path, os.path.join(dbg, time.strftime("%Y%m%d-%H%M%S") + ".wav"))
                for old in sorted(os.listdir(dbg))[:-20]:
                    os.remove(os.path.join(dbg, old))
            except OSError:
                pass
            os.remove(path)
        mode = (self.headers.get("X-Jarvis-Mode") or "wake").lower()
        log("heard:", repr(text), "mode:", mode, f"stt={time.time() - t0:.1f}s")
        if text.lower().strip(" .¡!¿?") in NOISE or len(text) < 2:
            self.send_response(204); self.end_headers(); return
        has_wake = bool(WAKE.search(text))
        followup = time.time() - state["last_reply"] < FOLLOWUP_S
        if mode != "ptt" and not has_wake and not followup:
            self.send_response(204); self.end_headers(); return
        prompt = WAKE.sub("", text, count=1).strip() or "Dime."
        remember("Tú", text)
        jid = uuid.uuid4().hex[:12]
        JOBS[jid] = {"heard": text, "reply": None, "audio": None}

        def work():
            t1 = time.time()
            with LOCK:
                reply = ask_claude(prompt)
            log("reply:", repr(reply), f"brain={time.time() - t1:.1f}s")
            remember("Jarvis", reply)
            audio = speak_wav(clean_for_speech(reply))
            state["last_reply"] = time.time()
            JOBS[jid].update(reply=reply, audio=audio)

        threading.Thread(target=work, daemon=True).start()
        state["last_reply"] = time.time()
        # 202 + short spoken ack so he knows he was heard; the app polls /result/<id>.
        self._send_audio(text, ACK, speak_wav(ACK), code=202, job=jid)

    def _photo(self):
        body = self._body()
        name = time.strftime("%Y%m%d-%H%M%S") + ".jpg"
        path = os.path.join(PHOTOS, name)
        open(path, "wb").write(body)
        ask = urllib.parse.unquote(self.headers.get("X-Jarvis-Ask") or "") or "¿Qué ves?"
        log("photo:", path, "ask:", ask)
        prompt = f"Mira esta foto de lo que estoy viendo ahora: {path}\n{ask}"
        with LOCK:
            reply = ask_claude(prompt)
        log("reply:", repr(reply))
        remember("Tú", "[foto] " + ask); remember("Jarvis", reply)
        self._reply(ask, reply)


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))   # so atexit stops whisper-server
    srv = http.server.ThreadingHTTPServer((HOST, PORT), H)
    srv.daemon_threads = True
    log(f"Jarvis server on http://{HOST}:{PORT}")

    def _warm():   # load the model and the GPU kernels before the first real phrase
        if start_whisper_server():
            silent = os.path.join(tempfile.gettempdir(), "jarvis-warm.wav")
            subprocess.run(["say", "-o", silent, "--data-format=LEI16@16000", "hola"], timeout=30)
            try:
                _transcribe_server(silent)
            except Exception:
                pass
    threading.Thread(target=_warm, daemon=True).start()
    srv.serve_forever()
