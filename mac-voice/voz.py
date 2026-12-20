#!/usr/bin/env python3
"""Hands-free voice control for Claude Code.
Listens to the Mac microphone, waits for the wake word "Claude", transcribes locally with
whisper-server (large-v3-turbo) and types the request into the Claude Code pane through herdr.
Replies are spoken by the Stop hook ~/.claude/bin/voz-hablar.sh."""
import numpy as np, sherpa_onnx
import array, io, json, math, os, re, subprocess, sys, time, urllib.request, uuid, wave, signal
sys.path.insert(0, os.path.expanduser('~/.claude/bin'))
try:
    import jarvis_kws
    KWS_OK = bool(jarvis_kws.templates()[0])
except Exception:
    KWS_OK = False

HOME = os.path.expanduser("~")
DIR = f"{HOME}/.claude/voz"
MODEL = f"{HOME}/.cache/whisper-cpp/ggml-large-v3-turbo.bin"
PORT = 8178          # full transcription of requests
WAKE_PORT = 8179     # fast server (-ac 768, ~0.3 s; 256 hallucinated a lot) for the rolling wake-word check
MIC = os.environ.get("VOZ_MIC", "Micrófono del MacBook Pro")
RATE, FRAME = 16000, 480                 # 30 ms frames
SEG_SILENCE = 0.5                        # silence that closes one speech segment
END_SILENCE = 2.0                        # extra silence after a request before sending it
WAIT_CMD = 10.0                           # time to wait for the request after only "Claude"
MIN_SPEECH = 0.35
MAX_SEG = 30.0
SOUND = "/System/Library/Sounds/{}.aiff"

WAKE = re.compile(r"^\W*(?:(?:oye|mira|hey|ey|eh|vale|ok|okay|hola|venga|bueno)[\s,]+)?"
                  r"(?:[jyhdc]h?[aeo][rl][vb][iey][sz]?\b|[kc]a[iy]r[oó]s?\b|[jy]e?[aeo]r[oa]?\s[vb]i[sz]\b|\bhar\s?vis|jervis|yervis|darius|d[aá]rius|[ck]l[aáo]u?d[eiy]?\b|cloud\b|clau\b)[\s,.:!?¡¿]*", re.I)
SEND = re.compile(r"[\s,.]*(?:entendido|gracias|vale)?[\s,]*(?:claude|clod|cloud)?[\s,]*"
                  r"(?:cambio(?: y corto)?|envíalo|envialo|envía|envia|eso es todo|ya está|ya esta|fin)[\s.!]*$", re.I)
CANCEL = re.compile(r"\b(cancela|cancelar|olvídalo|olvidalo|déjalo|dejalo|nada nada)\b[\s.!]*$", re.I)
STOP_LISTEN = re.compile(r"\b(deja|para|dejar|parar) de escuchar\b", re.I)
SHUT_UP = re.compile(r"^\W*(cállate|callate|silencio|para|stop|basta)\W*$", re.I)
JUNK = re.compile(r"^\W*(\[.*?\]|\(.*?\)|subtítulos.*|gracias por ver.*|amara\.org.*|suscríbete.*|¡?suscríbete.*)?\W*$", re.I)

CHUNK_THR = float(os.environ.get("VOZ_CHUNK_THR", "0.55"))  # per 0.5 s chunk: is this piece his voice?
VOICE_THR = float(os.environ.get("VOZ_THR", "0.45"))   # for the full request
WAKE_THR = float(os.environ.get("VOZ_WAKE_THR", "0.65"))  # the 2.5 s wake window is short and mixed with the TV   # cosine similarity needed to accept his voice
_ext, _vp = None, None

def load_voice():
    global _ext, _vp
    if os.path.exists(f"{DIR}/voiceprint.npy"):
        _ext = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=f"{DIR}/speaker.onnx", num_threads=2))
        _vp = np.load(f"{DIR}/voiceprint.npy")
    global _bg
    if os.path.exists(f"{DIR}/tv.npy") and _bg is None:
        _bg = np.load(f"{DIR}/tv.npy")   # recorded series audio: starting TV model

_bg = None   # running average embedding of what is usually heard (the TV): his score is judged against it
MARGIN = float(os.environ.get("VOZ_MARGIN", "-1"))
CMD_MARGIN = float(os.environ.get("VOZ_CMD_MARGIN", "-1"))  # request chunks: his score minus TV score

def embed(frames):
    x = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
    if len(x) < 16000 * 0.5:
        x = np.tile(x, int(16000 * 0.6 / max(len(x), 1)) + 1)
    st = _ext.create_stream(); st.accept_waveform(16000, x); st.input_finished()
    v = np.array(_ext.compute(st), dtype=np.float32)
    return v / np.linalg.norm(v)

_bg_pending = []   # (time, embedding): only committed to the TV model once no wake happened right after


def learn_bg(frames):
    """Background (TV) model. Embeddings wait 12 s; if he wakes me meanwhile they are dropped,
    so his own failed "Jarvis" attempts never teach the TV model his voice."""
    global _bg
    if not frames:
        return 0.0, 0.0
    v = embed(frames)
    now = time.time()
    _bg_pending.append((now, v))
    while _bg_pending and now - _bg_pending[0][0] > 12:
        _, u = _bg_pending.pop(0)
        _bg = u if _bg is None else 0.97 * _bg + 0.03 * u
    sb = float(v @ _bg / np.linalg.norm(_bg)) if _bg is not None else 0.0
    return float(v @ _vp), sb


def drop_recent_bg():
    _bg_pending.clear()

def is_him(frames, thr):
    """(ok, score, bg_score): his voice if close to his voiceprint AND clearly closer to it than to the TV average."""
    if _ext is None or not frames:
        return True, 1.0, 0.0
    v = embed(frames)
    sc = float(v @ _vp)
    if _bg is None:
        return sc >= thr, sc, 0.0
    sb = float(v @ _bg / np.linalg.norm(_bg))
    return sc >= thr and sc - sb >= MARGIN, sc, sb

def voice_score(frames):
    """Similarity of the loud frames to his voiceprint (1.0 if no voiceprint yet)."""
    if _ext is None or not frames:
        return 1.0
    x = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
    if len(x) < 16000 * 0.5:
        x = np.tile(x, int(16000 * 0.6 / max(len(x), 1)) + 1)   # very short "Jarvis": repeat it
    st = _ext.create_stream(); st.accept_waveform(16000, x); st.input_finished()
    v = np.array(_ext.compute(st), dtype=np.float32)
    return float(v @ _vp / np.linalg.norm(v))

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def play(name):
    vol = "2.5" if name in ("Hero", "Glass") else "1.5"
    subprocess.Popen(["afplay", "-v", vol, SOUND.format(name)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

_spk = [0.0, False]


def speaking():
    """Cached for 0.3 s: running pgrep on every 30 ms frame slowed the loop down."""
    now = time.time()
    if now - _spk[0] > 0.3:
        _spk[0] = now
        _spk[1] = os.path.exists(f"{DIR}/speaking") or subprocess.run(["pgrep", "-x", "say"], capture_output=True).returncode == 0
    return _spk[1]


_amb_ext = None
_MODE = ["wake"]


def amb_score(frames):
    """Speaker score for the ambient thread (own extractor: not shared across threads)."""
    global _amb_ext
    if _vp is None or not frames:
        return 0.0
    if _amb_ext is None:
        _amb_ext = sherpa_onnx.SpeakerEmbeddingExtractor(
            sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=f"{DIR}/speaker.onnx", num_threads=2))
    x = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
    st = _amb_ext.create_stream(); st.accept_waveform(16000, x); st.input_finished()
    v = np.array(_amb_ext.compute(st), dtype=np.float32)
    return float(v @ _vp / np.linalg.norm(v) / np.linalg.norm(_vp))


def _words(t):
    """Word stems (first 5 letters, no accents) so small transcription errors still match."""
    t = t.lower().translate(str.maketrans("áéíóúü", "aeiouu"))
    return [w[:5] for w in re.findall(r"\w+", t) if len(w) > 2]


def echo_overlap(text):
    """How much of text is my own spoken reply coming back through the mic. Only while I am speaking or
    just after (estimated speech time + 6 s), and judged on word PAIRS in order, so a phrase of his that
    merely shares topic words ("música", "ambiente") is not mistaken for my echo."""
    p = f"{DIR}/said.txt"
    try:
        said_txt = open(p).read()
        sw = _words(said_txt)
        if time.time() - os.path.getmtime(p) > len(sw) / 2.5 + 6:
            return 0.0
    except OSError:
        return 0.0
    w = _words(text)
    if len(w) < 2:
        return 1.0 if w and w[0] in sw else 0.0
    pairs = set(zip(sw, sw[1:]))
    tp = list(zip(w, w[1:]))
    return sum(x in pairs for x in tp) / len(tp)


_play = [0.0, False]
_PLAY_IGNORE = {"RobloxStudio", "say", "afplay", "RustDesk", "rustdesk", "coreaudiod", "vozmic", "Wispr Flow Helper", "Wispr Flow"}


def mac_playing():
    """True if some app on the Mac is playing sound (video, music, WhatsApp...). Its sound reaches the mic and
    sounds like him (e.g. his own Shorts), so ambient listening pauses then. Checked once per second."""
    now = time.time()
    if now - _play[0] > 1.0:
        _play[0] = now
        try:
            out = subprocess.run([f"{HOME}/.claude/bin/salida-activa"], capture_output=True, text=True, timeout=2).stdout
            pids = [l.split()[0] for l in out.splitlines() if l.strip()]
            names = subprocess.run(["ps", "-o", "comm=", "-p", ",".join(pids)], capture_output=True, text=True).stdout.split("\n") if pids else []
            _play[1] = any(n.strip() and os.path.basename(n.strip()) not in _PLAY_IGNORE for n in names)
        except Exception:
            _play[1] = False
    return _play[1]


def amb_busy(strict=True):
    """strict: also busy while a reply is pending (for spontaneous interventions). His own follow-ups only wait
    for the request recording; Claude Code queues messages typed while it works."""
    p = f"{DIR}/pending"   # waiting for Claude's spoken reply (stale after 2 min)
    if _MODE[0] != "wake":
        return True
    return strict and (speaking() or (os.path.exists(p) and time.time() - os.path.getmtime(p) < 120))

def rms(frame):
    a = array.array("h", frame)
    return math.sqrt(sum(x * x for x in a) / len(a)) if a else 0

def wav_bytes(pcm):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(pcm)
    return b.getvalue()

def boost(pcm):
    """Peak-normalize quiet/distant audio (max x16) so whisper doesn't hallucinate on it."""
    import numpy as _np
    a = _np.frombuffer(pcm, dtype=_np.int16).astype(_np.float32)
    if not a.size:
        return pcm
    pk = float(_np.percentile(_np.abs(a), 99.9)) or 1.0
    g = min(16.0, 22000.0 / pk)
    return pcm if g <= 1.2 else _np.clip(a * g, -32768, 32767).astype(_np.int16).tobytes()


def transcribe(pcm, port=PORT, prompt=""):
    bnd = uuid.uuid4().hex
    parts = []
    fields = [("response_format", "json"), ("language", "es"), ("temperature", "0.0")]
    if prompt:
        fields.append(("prompt", prompt))
    for k, v in fields:
        parts.append(f'--{bnd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{bnd}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
                 + wav_bytes(pcm) + b"\r\n")
    parts.append(f"--{bnd}--\r\n".encode())
    req = urllib.request.Request(f"http://127.0.0.1:{port}/inference", data=b"".join(parts),
                                 headers={"Content-Type": f"multipart/form-data; boundary={bnd}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        t = json.loads(r.read().decode()).get("text", "")
    t = " ".join(t.split())
    if t.strip(" .").lower() in ("claude", "jarvis") and len(pcm) < RATE * 2 * 0.6:
        return ""
    return "" if JUNK.match(t) else t

def target_pane():
    """Claude pane to type into: the focused herdr pane if it runs Claude, else the last one used, else any Claude pane."""
    try:
        panes = json.loads(subprocess.run(["herdr", "pane", "list"], capture_output=True, text=True, timeout=5).stdout)["result"]["panes"]
    except Exception:
        panes = []
    claude = [p for p in panes if p.get("agent") == "claude"]
    for p in claude:
        if p.get("focused"):
            return p["pane_id"]
    try:
        last = open(f"{DIR}/pane").read().strip()
    except OSError:
        last = ""
    if any(p["pane_id"] == last for p in claude):
        return last
    return claude[0]["pane_id"] if claude else last

def send_to_claude(text):
    play("Pop")   # instant "heard you" cue
    # spoken ack right away (he asked 20/12): the real answer only comes when Claude finishes working
    ack = __import__("random").choice(["Pillado", "Vale", "Oído", "Recibido", "Entendido", "Marchando", "Dalo por hecho", "Voy", "Ahora mismo", "Hecho, me pongo"])
    subprocess.Popen(["/bin/sh", "-c", 'pgrep -x say >/dev/null || say -r 200 "$1"', "sh", ack])
    pane = target_pane()
    msg = f"[voz] {text}"
    subprocess.run(["herdr", "pane", "send-text", pane, msg], check=False)
    time.sleep(0.15)
    subprocess.run(["herdr", "pane", "send-keys", pane, "Enter"], check=False)
    open(f"{DIR}/pending", "w").write(pane)
    open(f"{DIR}/pane", "w").write(pane)
    log("ENVIADO →", pane, msg)

def start_server():
    procs = []
    for port, extra in ((PORT, []), (WAKE_PORT, ["-ac", "768"])):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1); continue
        except Exception:
            pass
        procs.append(subprocess.Popen(["whisper-server", "-m", MODEL, "-l", "es", "--host", "127.0.0.1",
                                       "--port", str(port), "-t", "6", *extra],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for port in (PORT, WAKE_PORT):
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1); break
            except Exception:
                time.sleep(0.5)
        else:
            sys.exit("whisper-server no arrancó")
    class Group:
        def terminate(self):
            for p in procs: p.terminate()
    return Group()

def _vp_for(vpio):
    """Voiceprint matching the current mic path (VPIO changes the sound of his voice)."""
    global _vp
    f = f"{DIR}/voiceprint.vpio.npy" if vpio else f"{DIR}/voiceprint.npy"
    if _ext is not None and os.path.exists(f):
        _vp = np.load(f)


def mic():
    """Raw mic (best for distance) normally. While the Mac itself plays sound (music, video), switch to
    Apple voice processing (vozmic), which cancels the Mac's own audio (~20 dB in tests), so "Jarvis" is
    still heard over the music. Back to raw 3 s after the sound stops."""
    vm = f"{HOME}/.claude/bin/vozmic"
    raw_cmd = ["ffmpeg", "-hide_banner", "-loglevel", "quiet", "-f", "avfoundation", "-i", f":{MIC}",
               "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    force = bool(os.environ.get("VOZ_VPIO"))
    vpio = force
    ff = subprocess.Popen([vm] if vpio else raw_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    log("micrófono:", "voice processing de Apple" if vpio else "ffmpeg directo")
    import select
    last_play, n, fails = 0.0, 0, 0
    def start(vp):
        p = subprocess.Popen([vm] if vp else raw_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        return p
    while True:
        # watchdog: after switching mic paths ffmpeg sometimes hangs with no audio; restart it
        if not select.select([ff.stdout], [], [], 2.0)[0]:
            fails += 1
            log("micrófono sin audio, reinicio", "(vpio)" if vpio else "(directo)")
            ff.kill(); ff.wait()
            time.sleep(0.5)
            if fails >= 3 and vpio and not force:
                vpio = False; _vp_for(False)
            ff = start(vpio)
            continue
        fr = ff.stdout.read(FRAME * 2)
        if not fr:
            sys.exit("micrófono cerrado (¿permiso de micrófono?)")
        # watchdog 2: after sleep/wake the mic can keep sending pure digital silence (deaf for hours)
        z = locals().get("z", 0)
        z = z + 1 if max(abs(min(memoryview(fr).cast("h"))), max(memoryview(fr).cast("h"))) < 3 else 0
        if z > 200:                                   # ~6 s of exact zeros: a real room is never that quiet
            z = 0
            log("micrófono en silencio digital, reinicio", "(vpio)" if vpio else "(directo)")
            ff.kill(); ff.wait(); time.sleep(0.5)
            ff = start(vpio)
            continue
        fails = 0
        n += 1
        if not force and os.path.exists(vm) and n % 33 == 0:
            now = time.time()
            if mac_playing():
                last_play = now
            want = now - last_play < 3.0
            if want != vpio:
                ff.kill(); ff.wait()
                time.sleep(0.4)          # let the device leave/enter voice processing before reopening
                vpio = want
                ff = start(vpio)
                _vp_for(vpio)
                log("micrófono:", "voice processing (suena algo en el Mac)" if vpio else "ffmpeg directo")
        yield fr


def main():
    """Rolling wake-word detection that also works with a TV or music in the background.
    Wake: every ~1 s while there is sound, transcribe the last 3 s and look for the wake word.
    Request: record until he goes quiet (energy back to the background level), says an end word, or 30 s."""
    os.makedirs(DIR, exist_ok=True)
    for f in ("wake-debug.txt", "ambiente.txt", "log.txt"):   # keep debug logs small
        try:
            if os.path.getsize(f"{DIR}/{f}") > 1_000_000:
                lines = open(f"{DIR}/{f}").readlines()[-3000:]
                open(f"{DIR}/{f}", "w").writelines(lines)
        except OSError:
            pass
    open(f"{DIR}/pid", "w").write(str(os.getpid()))
    srv = start_server()
    signal.signal(signal.SIGTERM, lambda *a: (srv and srv.terminate(), sys.exit(0)))
    log("Escuchando. Di «Jarvis…» o «Claude…» para hablarme.")
    play("Glass")
    FPS = int(1 / 0.03)
    ring, ringl, energies, cmdl = [], [], [], []
    load_voice()
    log("huella de voz:", "sí" if _vp is not None else "no (acepto cualquier voz)")
    try:
        import ambiente
        amb = ambiente.Ambient(lambda pcm: transcribe(pcm, PORT), amb_score, send_to_claude, amb_busy, echo_overlap)
        log("modo ambiente: sí")
    except Exception as e:
        amb = None; log("modo ambiente: no", repr(e))
    mode, cmd, prefix = "wake", bytearray(), ""
    last_check, loud_recent, quiet_run, cmd_start, last_roll, voiced = 0.0, 0, 0, 0.0, 0.0, 0
    atime, check_cost = 0.0, 0.0   # audio clock (s of audio read) and last wake-check duration
    _t0, bi, floor = 0.0, [], 300
    for fr in mic():
        now = time.time()
        atime += 0.03
        if _t0:
            check_cost, _t0 = now - _t0, 0.0
        if speaking():
            ring.clear(); quiet_run = 0
            continue
        e = rms(fr)
        energies = (energies + [e])[-150:]
        floor = sorted(energies)[len(energies) // 4] if len(energies) > 20 else 300
        thr = max(floor * 1.3, 120)   # low gate: soft or distant voice still gets transcribed
        loud = e > thr
        ring = (ring + [fr])[-int(3.0 * FPS):]
        ringl = (ringl + [loud])[-int(3.0 * FPS):]
        loud_recent = FPS if loud else max(0, loud_recent - 1)
        _MODE[0] = mode
        if mode == "wake":
            if amb:
                if mac_playing() and not amb.forced:   # he called me: take his request even over music
                    if amb.utt: amb.reset()
                else:
                    amb.feed(fr, loud)
            nfr = locals().get("nfr", 0) + 1
            # audio clock, not wall clock: if a check is slow, the next one waits for that much NEW audio,
            # so the loop never falls behind the mic (it used to lag tens of seconds and re-read old audio)
            if loud_recent and atime - last_check > max(0.35, check_cost) and len(ring) > FPS // 2:
                last_check = atime
                _t0 = time.time()
                text = transcribe(b"".join(ring[-int(2.5 * FPS):]), WAKE_PORT)
                if not text:
                    continue
                with open(f"{DIR}/wake-debug.txt", "a") as dbg:
                    dbg.write(time.strftime("%H:%M:%S ") + text + "\n")
                m = re.search(WAKE.pattern.lstrip("^"), text, re.I)
                if not m and re.search(r"[vb]is|[jy]ar|ar[vb]|[vb]iste|ervi|arbi", text, re.I):
                    # fast model half-heard it: re-check same audio with the accurate model
                    text2 = transcribe(b"".join(ring[-int(2.5 * FPS):]), PORT) or ""
                    with open(f"{DIR}/wake-debug.txt", "a") as dbg:
                        dbg.write(time.strftime("%H:%M:%S ") + "[2a] " + text2 + "\n")
                    m = re.search(WAKE.pattern.lstrip("^"), text2, re.I)
                    if m: text = text2
                    elif re.match(r"^\W*(?:[a-z]{0,3}\s)?[vb]is\b", text2 or text, re.I):
                        # "Jar" (soft /x/) lost at distance: bare "vis" at start counts if voice is clearly his
                        lf = [f for f, l in zip(ring, ringl) if l]
                        ok, sc, _ = is_him(lf if len(lf) * 0.03 >= 0.6 else ring[-int(2.5 * FPS):], 0.62)
                        if ok:
                            text = text2 or text
                            m = re.match(r"^\W*(?:[a-z]{0,3}\s)?[vb]is\b", text, re.I)
                if not m and KWS_OK:
                    # personal detector: his own recorded "Jarvis" (MFCC + DTW), fused with whisper hints
                    try:
                        hit, ks = jarvis_kws.detect(b"".join(ring[-int(2.2 * FPS):]))
                    except Exception:
                        hit, ks = False, 9e9
                    # his "Jarvis" reaches whisper as "Ya, Luis", "Ya lo hizo", "Ya viste", "Darby's"...
                    hint = re.search(r"^\W*(?:ya\b|darb|derb|garb|cerbiz|darviz|jarub|lerbil|darru)", text, re.I) \
                        if len(text.split()) <= 5 else None
                    if hint:
                        with open(f"{DIR}/wake-debug.txt", "a") as dbg:
                            dbg.write(time.strftime("%H:%M:%S ") + f"[hint kws {ks:.3f}] " + text + "\n")
                    # tight: "Ya comienza a diner", "¿Ya dijiste?" (0.52) woke me up in normal talk
                    if hint and not hit and ks < jarvis_kws.templates()[1] + 0.04 and len(text.split()) <= 3:
                        lf = [f for f, l in zip(ring, ringl) if l]
                        hit = is_him(lf if len(lf) * 0.03 >= 0.6 else ring[-int(2.5 * FPS):], 0.6)[0]
                    if hit:
                        try:
                            os.makedirs(f"{DIR}/jarvis/auto", exist_ok=True)
                            with wave.open(f"{DIR}/jarvis/auto/{int(time.time())}.wav", "wb") as w:
                                w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
                                w.writeframes(b"".join(ring[-int(2.2 * FPS):]))
                        except Exception:
                            pass
                        with open(f"{DIR}/wake-debug.txt", "a") as dbg:
                            dbg.write(time.strftime("%H:%M:%S ") + f"[kws {ks:.3f}] " + text + "\n")
                        m = re.match(r".*", text)   # the whole wake text was the mangled "Jarvis": no prefix
                if m:
                    lf = [f for f, l in zip(ring, ringl) if l]
                    clean = re.search(r"\b(jarvis|yarvis)\b", text, re.I)
                    ok, sc, sb = is_him(lf if len(lf) * 0.03 >= 0.6 else ring[-int(2.5 * FPS):],
                                        0.52 if clean else WAKE_THR)
                    if not ok:
                        log(f"otra voz ({sc:.2f}/fondo {sb:.2f}) ignorada:", text); continue
                    prefix = text[m.end():].strip()
                    drop_recent_bg()
                    if amb and amb.forced and time.time() - amb.forced["t"] < 20 \
                            and not os.path.exists(f"{DIR}/ambiente-off"):
                        # already listening for his request: a second "Jarvis" in the same talk changes nothing
                        ring.clear(); ringl.clear(); last_check = atime + 1.0
                        continue
                    if amb:
                        before = amb.take_text()   # what he said in this same phrase before "Jarvis"
                        pre_words = text[:m.start()].strip()
                        if before:                       # whole phrase so far (ambient had it)
                            prefix = before
                            if pre_words or len(before.split()) > len(text.split()):
                                text = "(mitad de frase) " + text
                        elif pre_words:                  # words before "Jarvis" in the wake window: keep them
                            prefix = text.strip()
                            text = "(mitad de frase) " + text
                    log(f"DESPIERTO ({sc:.2f}):", text)
                    # mid-sentence: soft tick instead of the loud beep (he could not tell it had heard "Kairo")
                    play("Tink" if text.startswith("(mitad de frase)") else "Hero")
                    if amb and not os.path.exists(f"{DIR}/ambiente-off"):
                        # fast path: the ambient pipeline (streaming transcription, smart end) takes the request
                        amb.force(prefix)
                        ring.clear(); ringl.clear(); last_check = atime + 1.0
                        continue
                    mode, cmd, quiet_run, cmd_start, last_roll, voiced, cmdl = "cmd", bytearray(), 0, now, now, 0, []
                    cfr, cloud, chunks, last_mine, mine_n = [], [], [], now, 0   # per-frame audio/loudness, (start,end,mine) chunks
                    ring.clear(); ringl.clear()
            continue
        # mode == "cmd": recording the request
        cmd.extend(fr)
        cfr.append(fr); cloud.append(loud)
        if loud: cmdl.append(fr)
        quiet_run = 0 if loud else quiet_run + 1
        voiced += 1 if loud else 0
        dur = len(cmd) / 2 / RATE
        CH = 16                                   # 0.48 s chunks, judged with the last ~1 s of loud audio
        if len(cfr) % CH == 0:
            a = len(cfr) - CH
            win = [f for f, l in zip(cfr[-2 * CH:], cloud[-2 * CH:]) if l]
            if _vp is None:
                mine = sum(cloud[a:]) >= 4
            elif sum(cloud[a:]) >= 4 and len(win) >= 10:
                mine, sc, sb = is_him(win, CHUNK_THR)
                if mine and _bg is not None and sc - sb < CMD_MARGIN:
                    mine = False   # sounds more like the TV than like him
                with open(f"{DIR}/wake-debug.txt", "a") as dbg:
                    dbg.write(f"  trozo {a * 0.03:.1f}s voz={sc:.2f} fondo={sb:.2f} {'MÍO' if mine else 'otro'}\n")
            else:
                mine = False
            chunks.append((a, len(cfr), mine))
            if mine:
                last_mine, mine_n = now, mine_n + 1
        said_something = bool(prefix) or mine_n >= 2                 # he really started talking
        his_silence = now - last_mine >= END_SILENCE + 1.0 if mine_n else False   # TV/people keep the room loud: end on 3 s without HIS voice
        done = (said_something and (quiet_run * 0.03 >= END_SILENCE or his_silence)) or dur >= 45 \
               or (not said_something and now - cmd_start > WAIT_CMD)
        if not done and dur > 2.5 and now - last_roll > 2.0:        # end words work even with a TV on
            last_roll = now
            tail = transcribe(bytes(cmd[-int(2.5 * RATE * 2):]), WAKE_PORT)
            if SEND.search(tail) or CANCEL.search(tail):
                done = True
        if not done:
            continue
        # keep only his chunks (plus one chunk of margin each side) so the TV is not transcribed
        keep = set()
        for i, (a, b, m) in enumerate(chunks):
            if m:
                keep.update(j for j in (i - 1, i, i + 1) if 0 <= j < len(chunks))
        if _vp is not None and keep:
            sel = [i for i in sorted(keep)]
            pcm = b"".join(b"".join(cfr[chunks[i][0]:chunks[i][1]]) for i in sel)
            if sel[-1] == len(chunks) - 1:
                pcm += b"".join(cfr[chunks[-1][1]:])
            cmdl = [f for i in sel for f, l in zip(cfr[chunks[i][0]:chunks[i][1]], cloud[chunks[i][0]:chunks[i][1]]) if l]
        else:
            pcm = bytes(cmd)
        heard = transcribe(pcm) if (mine_n or voiced * 0.03 >= 0.4) else ""
        if re.fullmatch(r"\W*(gracias|gracias por ver(lo)?|sí|no|vale)\W*", heard, re.I) and voiced * 0.03 < 1.0:
            heard = ""                                   # typical whisper hallucinations on near-silence
        heard = WAKE.sub("", heard, count=1).strip() if WAKE.match(heard) else heard   # repeated "Jarvis" is not a request
        text = (prefix + " " + heard).strip()
        mode, prefix = "wake", ""
        ring.clear(); ringl.clear(); last_check = atime + 1.0
        log("oído:", text)
        if SHUT_UP.match(text):
            subprocess.run(["pkill", "-x", "say"]); continue
        if STOP_LISTEN.search(text):
            play("Basso"); log("apagado por voz"); srv and srv.terminate(); return
        if CANCEL.search(text):
            play("Basso"); log("cancelado"); continue
        m = SEND.search(text)
        if m:
            text = text[:m.start()].strip()
        ok, sc, sb = is_him(cmdl, VOICE_THR) if heard else (True, 1.0, 0.0)
        if text and not ok:
            play("Bottle"); log(f"petición con otra voz ({sc:.2f}/fondo {sb:.2f}) descartada:", text); continue
        if text:
            play("Pop"); send_to_claude(text)
        else:
            play("Bottle"); log("sin petición")

if __name__ == "__main__":
    main()
