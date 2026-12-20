"""Local backup brain for Jarvis (works without internet or when the Claude limit is reached).

Runs Qwen3.5 9B abliterated (4-bit MLX) through mlx_lm.server on 127.0.0.1, started on demand
and stopped after IDLE_S seconds without use, so the 16 GB Mac does not keep ~6 GB busy all day.

The model gets a few tools. Anything with effects outside the Mac (send, buy, publish) is refused,
and risky shell commands (delete, move, kill, shutdown...) are held until Guillermo confirms with
"sí" in his next sentence. This rule lives here in code, not in the model, because the model is
uncensored and would not stop on its own.
"""
import json, os, re, socket, subprocess, threading, time, urllib.request

HOME = os.path.expanduser("~")
LLM = os.path.join(HOME, "Jarvis", "llm")
MODEL = os.path.join(LLM, "qwen35-9b-abliterated-4bit")
PY = os.path.join(LLM, ".venv", "bin", "python")
PORT = 8766
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
IDLE_S = 600
MAX_TURNS = 20          # remembered messages (short memory for a voice chat)
GYM = os.path.join(HOME, "Documents", "Gym")

SYSTEM = (
    "Eres Jarvis, el asistente de Guillermo (estudiante de 2º de SMR en Madrid, va al gym). "
    "Ahora funcionas en modo local, sin internet, dentro de su Mac. Respondes por voz: en español, "
    "corto (1-3 frases), sin markdown, listas, emojis ni enlaces. Usa las herramientas cuando haga falta; "
    "La hora, la fecha y sus registros te llegan abajo como datos reales: úsalos tal cual y, si algo no está ahí, "
    "di que no lo sabes. Para hacer cosas en el Mac llama a una herramienta; nunca digas que has hecho algo sin "
    "haberla llamado. Las preguntas de conocimiento general (nutrición, gym, clase, "
    "cultura) respóndelas tú directamente, sin herramientas. No empieces con saludos."
)

TOOLS = [
    {"type": "function", "function": {"name": "hora", "description": "Fecha y hora actuales del Mac.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "musica",
        "description": "Controla Spotify en el Mac. accion: pausa, seguir, siguiente, anterior, que, poner. "
                       "Para poner, objetivo es un alias conocido (ariana, thank u next, feliz navidad 8, arcangel) "
                       "o un URI spotify:.",
        "parameters": {"type": "object", "properties": {"accion": {"type": "string"}, "objetivo": {"type": "string"}},
                       "required": ["accion"]}}},
    {"type": "function", "function": {"name": "volumen_mac", "description": "Pone el volumen del Mac (0-100).",
        "parameters": {"type": "object", "properties": {"nivel": {"type": "integer"}}, "required": ["nivel"]}}},
    {"type": "function", "function": {"name": "apuntar",
        "description": "Apunta una línea en su registro: archivo comidas o entrenos.",
        "parameters": {"type": "object", "properties": {"archivo": {"type": "string", "enum": ["comidas", "entrenos"]},
                       "texto": {"type": "string"}}, "required": ["archivo", "texto"]}}},
    {"type": "function", "function": {"name": "leer",
        "description": "Lee las últimas líneas de su registro de comidas, entrenos o despensa.",
        "parameters": {"type": "object", "properties": {"archivo": {"type": "string",
                       "enum": ["comidas", "entrenos", "despensa"]}}, "required": ["archivo"]}}},
    {"type": "function", "function": {"name": "comando",
        "description": "Ejecuta un comando de terminal (zsh) en el Mac y devuelve la salida. Para abrir apps, "
                       "consultar cosas del sistema, etc.",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]}}},
]

# Commands with effects that need his "sí" first; outward actions are refused outright.
RISKY = re.compile(r"\b(rm|rmdir|mv|dd|kill|killall|pkill|shutdown|reboot|halt|sudo|chmod|chown|diskutil|"
                   r"launchctl|defaults\s+write|trash|truncate|srm|git\s+(push|reset|clean))\b|>\s*[~/\w]", re.I)
OUTWARD = re.compile(r"(whatsapp|wa-nuevos|mail|sendmail|imessage|messages|curl\s+.*-(d|F|X\s*POST)|"
                     r"compra|buy|checkout|publica|upload|youtube)", re.I)
YES = re.compile(r"^\s*(s[ií]|vale|confirmo|hazlo|adelante|dale)\b", re.I)

_state = {"proc": None, "last": 0.0, "history": [], "pending": None}
_lock = threading.Lock()


def available():
    return os.path.isdir(MODEL) and os.path.exists(PY)


def _up():
    try:
        socket.create_connection(("127.0.0.1", PORT), timeout=0.5).close()
        return True
    except OSError:
        return False


def _ensure_server():
    if _up():
        return
    p = _state["proc"]
    if p is None or p.poll() is not None:
        log = open(os.path.join(LLM, "server.log"), "a")
        _state["proc"] = subprocess.Popen(
            [PY, "-m", "mlx_lm.server", "--model", MODEL, "--host", "127.0.0.1", "--port", str(PORT)],
            stdout=log, stderr=log)
    for _ in range(240):            # model load can take a while the first time
        if _up():
            return
        time.sleep(0.5)
    raise RuntimeError("el modelo local no arranca")


def _reaper():
    while True:
        time.sleep(60)
        p = _state["proc"]
        if p and p.poll() is None and time.time() - _state["last"] > IDLE_S:
            p.terminate()
            _state["proc"] = None


threading.Thread(target=_reaper, daemon=True).start()


def _sh(cmd, timeout=30):
    r = subprocess.run(["/bin/zsh", "-lc", cmd], capture_output=True, text=True, timeout=timeout)
    return ((r.stdout or "") + (r.stderr or "")).strip()[-1500:] or "(sin salida)"


def _run_tool(name, args):
    if name == "hora":
        return _sh("date '+%A %d de %B de %Y, %H:%M'")
    if name == "musica":
        acc = (args.get("accion") or "que").lower()
        obj = (args.get("objetivo") or "").strip()
        if obj.lower() in ("arcangel", "arcángel"):
            obj = "spotify:artist:4SsVbpTthjScTS7U2hmr1X"
        cmd = [os.path.join(HOME, ".claude/bin/spotify.sh"), acc] + ([obj] if acc == "poner" else [])
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip() or "hecho"
    if name == "volumen_mac":
        n = max(0, min(100, int(args.get("nivel", 50))))
        subprocess.run(["osascript", "-e", f"set volume output volume {n}"], timeout=10)
        return f"volumen del Mac al {n}"
    if name in ("apuntar", "leer"):
        f = os.path.join(GYM, f"{args.get('archivo', 'comidas')}.md")
        if name == "leer":
            return open(f).read()[-2500:] if os.path.exists(f) else "no existe"
        with open(f, "a") as fh:
            fh.write(f"\n- {time.strftime('%Y-%m-%d %H:%M')} (Jarvis local): {args.get('texto', '').strip()}\n")
        return "apuntado"
    if name == "comando":
        cmd = args.get("cmd", "")
        if OUTWARD.search(cmd):
            return "BLOQUEADO: enviar, comprar o publicar no se hace en modo local. Díselo a Guillermo."
        if RISKY.search(cmd):
            _state["pending"] = cmd
            return ("PENDIENTE DE CONFIRMAR: no se ha ejecutado. Pregunta a Guillermo si confirma exactamente "
                    f"esto: {cmd}")
        return _sh(cmd)
    return "herramienta desconocida"


def _chat(messages, tools=True):
    b = {"model": MODEL, "messages": messages, "max_tokens": 400, "temperature": 0.6,
         "chat_template_kwargs": {"enable_thinking": False}}
    if tools:
        b["tools"] = TOOLS
    body = json.dumps(b).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)["choices"][0]["message"]


def _clean(t):
    t = re.sub(r"<think>.*?</think>", "", t or "", flags=re.S)
    return t.strip()


MUSIC = re.compile(r"\b(pausa|para(r)? la m[uú]sica|quita la m[uú]sica|siguiente canci[oó]n|pasa(la)? de canci[oó]n|"
                   r"canci[oó]n anterior|(pon|reanuda|sigue con) la m[uú]sica|pon(me)? (m[uú]sica de |a )?(arc[aá]ngel|ariana))",
                   re.I)
FOOD = re.compile(r"\b(com(ido|er|ida)|cena|desayun|merienda|prote[ií]na de hoy|kcal|calor[ií]as)\b", re.I)
GYMQ = re.compile(r"\b(entren(o|ado|amiento)|gym|gimnasio|series|rutina)\b", re.I)


APPS = {"calculadora": "Calculator", "notas": "Notes", "calendario": "Calendar", "ajustes": "System Settings",
        "fotos": "Photos", "musica": "Spotify", "música": "Spotify", "navegador": "Google Chrome",
        "chrome": "Google Chrome", "terminal": "Terminal", "mensajes": "Messages", "recordatorios": "Reminders"}


def _direct_music(t):
    """Fast path for common music orders: small models often claim to do it without calling the tool."""
    l = t.lower()
    if re.search(r"pausa|para(r)? la m|quita la m", l):
        return _run_tool("musica", {"accion": "pausa"}), "Pausada."
    if re.search(r"siguiente|pasa", l):
        return _run_tool("musica", {"accion": "siguiente"}), None
    if "anterior" in l:
        return _run_tool("musica", {"accion": "anterior"}), None
    if "arc" in l:
        return _run_tool("musica", {"accion": "poner", "objetivo": "arcangel"}), None
    if "ariana" in l:
        return _run_tool("musica", {"accion": "poner", "objetivo": "ariana"}), None
    return _run_tool("musica", {"accion": "seguir"}), "Sigo con la música."


def _context(prompt):
    """Facts the model cannot know, injected so it does not invent them."""
    c = ["Ahora mismo: " + _sh("LC_TIME=es_ES.UTF-8 date '+%A %d de %B de %Y, %H:%M'")]
    if FOOD.search(prompt):
        c.append("Su registro de comidas (final):\n" + _run_tool("leer", {"archivo": "comidas"})[-1800:])
    if GYMQ.search(prompt):
        c.append("Su registro de entrenos (final):\n" + _run_tool("leer", {"archivo": "entrenos"})[-1800:])
    return "\n\n".join(c)


def ask(prompt):
    """One spoken turn with the local model. Returns the reply text."""
    with _lock:
        _state["last"] = time.time()
        pend = _state["pending"]
        if pend:
            _state["pending"] = None
            if YES.search(prompt):
                out = _sh(pend)
                prompt = f"(Guillermo confirmó y se ejecutó: {pend}. Salida: {out[:500]}) Díselo en una frase."
            else:
                prompt = f"(No confirmó el comando «{pend}», no se ejecutó.) {prompt}"
        m_open = re.search(r"\babre(me)?\s+(la |el |los |las )?(app(licaci[oó]n)? (de )?)?([\w .]+?)[.!?]*$", prompt, re.I)
        if m_open:
            app = m_open.group(6).strip()
            app = APPS.get(app.lower(), app)
            r = subprocess.run(["open", "-a", app], capture_output=True, text=True, timeout=15)
            return f"Abro {app}." if r.returncode == 0 else f"No encuentro la app {app}."
        if MUSIC.search(prompt):
            out, fixed = _direct_music(prompt)
            _state["last"] = time.time()
            return fixed or ("Puesto: " + out.split("|")[0].strip() if "—" in out else "Hecho.")
        _ensure_server()
        hist = _state["history"]
        sysmsg = SYSTEM + "\n\nDatos reales (úsalos, no inventes otros):\n" + _context(prompt)
        msgs = [{"role": "system", "content": sysmsg}] + hist + [{"role": "user", "content": prompt}]
        reply = ""
        for i in range(5):          # tool-call loop; the last round has no tools, so it must answer
            m = _chat(msgs, tools=i < 4)
            calls = m.get("tool_calls") or []
            if not calls:
                reply = _clean(m.get("content"))
                break
            msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
            for c in calls:
                fn = c.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                try:
                    res = _run_tool(fn.get("name"), args)
                except Exception as e:
                    res = f"error: {e}"
                msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": str(res)})
        reply = reply or "Hecho."
        hist += [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]
        del hist[:-MAX_TURNS]
        _state["last"] = time.time()
        return reply
