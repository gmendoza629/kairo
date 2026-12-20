"""Ambient mode for voz.py ("Iron Man Jarvis"): without the wake word, every phrase heard is transcribed
in a background thread, kept as a short conversation log, and a fast judge (Claude Haiku) decides whether
Jarvis should step in: he talks to Jarvis but the wake word was missed, he asks himself something out loud,
someone asks him something he doesn't know, or help is clearly useful. TV/series dialog and private chat: no.
Off switch: create ~/.claude/voz/ambiente-off"""
import collections, concurrent.futures, json, os, queue, re, subprocess, threading, time
import numpy as np

DIR = os.path.expanduser("~/.claude/voz")
RATE = 16000
LOG = f"{DIR}/ambiente.txt"
COOLDOWN = 25          # s between spontaneous interventions
HIM = 0.74             # speaker score above which a phrase is probably his (long phrases; TV is usually 0.6-0.77)
JUNK = re.compile(r"^\W*(gracias\W*|cough\W*|tos\W*|ja\W*|ah\W*|uf+\W*|hmm*\W*|¿?qu[eé]( pasa)?\W*|no\W*|s[ií]\W*|ya\W*|eh\W*|mm+\W*|\*.*\*|subt[ií]tulos.*|suscr[ií]bete.*)*$", re.I)

HALLU = {"gracias", "qué", "que", "pasa", "no", "sí", "si", "ya", "vale", "hasta", "la", "próxima", "cough", "ja", "y", "eh"}
UNFINISHED = re.compile(r"(\b(que|de|del|y|e|o|u|pero|porque|para|por|con|sin|en|a|al|el|la|los|las|un|una|mi|tu|su|"
                        r"ser[ií]a|podr[ií]as|puedas|quiero|como|cuando|si|lo|le|me|te|se|es|est[aá]|muy|m[aá]s)\W*|\.\.\.|…|,)\s*$", re.I)

DIRECT = re.compile(r"\b(me (escuchas|oyes|entiendes)|puedes|podr[ií]as|sabes (si|qu[eé]|cu[aá]l|c[oó]mo|d[oó]nde|cu[aá]nto)|crees|te (he|acabo|estoy)|dirigido a ti|(va|es) para ti|hablando contigo|jarvis|kairo|cairo|claude|pon(me)?\b|"
                    r"b[aá]ja(le)?|s[uú]be(le)?|dime|busca|abre|manda|qu[eé] hora)", re.I)

JUDGE = """Eres el filtro de Jarvis, el asistente por voz de Guillermo (estudiante de 2º SMR en Madrid, crea vídeos, entrena).
Jarvis oye la habitación todo el rato: a Guillermo, a otras personas y a la serie/tele de fondo.
Las etiquetas de hablante son aproximadas: "él?" = probablemente Guillermo, "otro?" = tele u otra persona.
Decide si Jarvis debe intervenir AHORA por la ÚLTIMA frase, como el Jarvis de Iron Man: útil, oportuno, nunca pesado.
Intervenir SÍ cuando:
- Guillermo le habla a Jarvis/Claude aunque el nombre salga mal transcrito ("ya Luis", "Darby's", "Garbis", "ya ves" al inicio de una orden, "Clau").
- Guillermo da una orden o pide algo a la máquina ("pon la serie", "baja el volumen", "¿qué hora es?").
- Guillermo se pregunta algo en voz alta que Jarvis puede resolver ("¿cuándo era el examen?", "no me acuerdo de cómo se hacía...").
- Alguien le pregunta algo a Guillermo y él duda o no lo sabe, y Jarvis sabe la respuesta.
- Guillermo habla en segunda persona ("tú", "te", "¿me escuchas?", "¿no?", "¿sabes...?") o habla del propio sistema/Jarvis/voz,
  y en la conversación reciente no hay otra persona real respondiéndole: asume que habla con Jarvis. Suele estar solo con Jarvis.
- Guillermo plantea una idea o pregunta abierta en voz alta (aunque sea larga o filosófica): Jarvis puede opinar.
Intervenir NO cuando: es diálogo de la serie/tele/vídeo, charla normal con otra persona, comentarios sin pregunta,
frases sueltas o sin sentido (errores de transcripción). Si es Guillermo (él?) y hay duda: SÍ. Si es otro? y hay duda: NO.
Responde SOLO JSON en una línea: {"intervenir": true|false, "motivo": "<muy corto>", "peticion": "<qué quiere o pregunta Guillermo, en 1 frase; NO respondas tú ni supongas qué sabe Jarvis: Jarvis tiene sus archivos y herramientas>"}"""


class Ambient:
    def __init__(self, transcribe, embed_score, send, busy, echo=lambda t: 0.0):
        self.transcribe, self.embed_score, self.send, self.busy, self.echo = transcribe, embed_score, send, busy, echo
        self.q = queue.Queue(maxsize=4)
        self.hist = collections.deque(maxlen=14)   # (time, label, text)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.forced = None   # set by the wake word: the next phrase goes straight to Claude
        self.reset()
        try:
            self.last_int = os.path.getmtime(f"{DIR}/ambiente-last")
        except OSError:
            self.last_int = 0.0
        threading.Thread(target=self._worker, daemon=True).start()

    def reset(self):
        self.utt, self.loudn, self.quiet = [], 0, 0
        self.cut, self.parts = 0, []   # streaming: frames already sent for transcription, their futures

    def force(self, prefix=""):
        """Wake word heard: send his next phrase directly (same fast path as ambient). If he already said
        everything together with "Jarvis" (prefix) and then stays quiet 1.2 s, send just that."""
        if self.forced:   # "Jarvis" said again while already listening: keep what we had
            self.forced["prefix"] = (self.forced["prefix"] + " " + prefix).strip()
            self.forced["q"] = 0
        else:
            self.forced = {"t": time.time(), "prefix": prefix.strip(), "q": 0}

    def take_text(self):
        """When the wake word fires in the middle of a phrase: the phrase so far (already partly transcribed),
        so the request keeps what he said before "Jarvis". Empty if there was no real phrase."""
        try:
            if self.loudn < 30:
                return ""
            if len(self.utt) - self.cut > 5:
                self._piece(self.cut, len(self.utt))
            return " ".join((p.result(timeout=10) or "").strip() for p in self.parts).strip()
        except Exception:
            return ""
        finally:
            self.reset()

    def _piece(self, a, b):
        pcm = b"".join(f for f, _ in self.utt[a:b])
        self.parts.append(self.pool.submit(self.transcribe, pcm))

    def feed(self, fr, loud):
        """Called per 30 ms frame while waiting for the wake word. While he talks, each piece ending in a short
        pause (0.3 s, after >= 2.5 s) is transcribed right away; the phrase ends at 0.8 s of quiet, so only
        the last short piece is left to transcribe then (lower latency, no earlier cut)."""
        if os.path.exists(f"{DIR}/ambiente-off"):
            # ambient off: nothing may stay pending here (a stuck "forced" made voz.py ignore every "Jarvis")
            if self.forced or self.utt:
                self.forced = None; self.reset()
            return
        f = self.forced
        if f and time.time() - f["t"] > 20:           # safety net: never stay "listening" for ever
            self.forced = None; f = None
        if f and not self.utt and not loud:
            f["q"] += 1
            if f["prefix"] and f["q"] >= 67:          # request was all in the wake phrase (2 s quiet: he pauses mid-request)
                self.forced = None
                self.q.put((time.time(), None, f["prefix"]))
            elif f["q"] >= 330:                       # 10 s and nothing: give up
                self.forced = None
        if loud or self.utt:
            self.utt.append((fr, loud))
        if loud:
            self.loudn += 1; self.quiet = 0
        elif self.utt:
            self.quiet += 1
        if self.utt and self.quiet == 10 and len(self.utt) - self.cut >= 83 and self.loudn >= 25:
            self._piece(self.cut, len(self.utt)); self.cut = len(self.utt)
        if self.utt and (self.quiet >= 27 or len(self.utt) >= 20 * 33):
            if self.loudn >= 25:   # at least ~0.75 s of voice
                if len(self.utt) - self.cut > self.quiet + 3:
                    self._piece(self.cut, len(self.utt))
                try:
                    self.q.put_nowait((time.time(), self.utt, self.parts))
                except queue.Full:
                    pass
            self.reset()

    def _worker(self):
        """Never dies: any error is logged and the loop goes on (a crash here left voice mode deaf)."""
        pending = None
        while True:
            try:
                item = pending or self.q.get()
                pending = None
                t, utt, parts = item
                if utt is None:                   # forced request already complete (text in parts)
                    self._mark(time.time()); self.last_forced = time.time(); self.send(parts); continue
                # he may just be pausing to think: if the phrase sounds unfinished, wait up to 3 s for the
                # rest (otherwise 0.6 s) and join both pieces into one message
                while True:
                    txt = " ".join((p.result(timeout=30) or "").strip() for p in parts)
                    hold = 3.0 if UNFINISHED.search(txt) else 0.6
                    try:
                        nxt = self.q.get(timeout=hold)
                    except queue.Empty:
                        break
                    if nxt[1] is None:            # a forced request: handle it right after this one
                        pending = nxt; break
                    t, utt, parts = nxt[0], utt + nxt[1], parts + nxt[2]
                self._handle(t, utt, parts)
            except Exception as e:
                self._log(f"error {e!r}")

    def _with_before(self, text):
        """Prepend what he said just before (last 25 s) that was not sent, e.g. a phrase scored a bit low."""
        # only phrases that sound like him and not like TV dialogue ("- ¡Qué horror! - ...")
        prev = [c for a, b, c, d in getattr(self, "unsent", [])[:-1]
                if d >= 0.78 and not re.search(r"(^|\s)-\s", c) and len(c.split()) >= 3]
        self.unsent = []
        return " ".join(prev + [text])

    def _mark(self, t):
        self.last_int = t
        open(f"{DIR}/ambiente-last", "w").close()

    def _log(self, s):
        with open(LOG, "a") as f:
            f.write(time.strftime("%H:%M:%S ") + s + "\n")

    def _handle(self, t, utt, parts):
        text = " ".join((p.result(timeout=30) or "").strip() for p in parts).strip()
        self._log(f"(listo en {time.time() - t:.1f}s, {len(parts)} trozos)")
        f, self.forced = self.forced, None
        if f:                                     # he called me: no filters, straight to Claude
            full = (f["prefix"] + " " + text).strip()
            if full and self.echo(text) < 0.5:
                self._log(f"llamada: {full}")
                self._mark(time.time()); self.last_forced = time.time(); self.send(full)
            return
        text = re.sub(r"(\s*¡?gracias[.!]*)+\s*$", "", text, flags=re.I).strip()   # whisper's tail hallucination
        if not text or JUNK.match(text) or len(text.split()) < 3:
            return
        w = re.findall(r"\w+", text.lower())
        if w and sum(x in HALLU for x in w) / len(w) >= 0.6:   # whisper's silence hallucinations ("Gracias. ¿Qué pasa?")
            self._log(f"alucinación, ignorado: {text}"); return
        sc = self.embed_score([f for f, l in utt if l][-100:])   # last ~3 s of voice is enough, and faster
        ec = self.echo(text)
        if ec >= 0.5 and not (sc >= HIM and ec < 0.9):   # his own voice repeating my words is a follow-up, not echo
            self._log(f"eco mío, ignorado ({sc:.2f}): {text}"); return
        thr = 0.6 if time.time() - getattr(self, "last_int", 0) < 90 else HIM   # mid-conversation with me: short follow-ups score lower
        label = "él?" if sc >= thr and not re.search(r"(^|\s)-\s", text) else "otro?"   # "- a - b": TV dialogue
        self.hist.append((t, label, text))
        self.unsent = [(a, b, c, d) for a, b, c, d in getattr(self, "unsent", []) if t - a < 25] + [(t, label, text, sc)]
        self._log(f"{label} {sc:.2f} {text}")
        if label != "él?" and "?" not in text and not re.search(r"\b(puedes|podr[ií]as|jarvis|kairo|cairo)\b", text, re.I):
            return          # TV/others: only questions could be for him
        now = time.time()
        if label == "él?" and now - getattr(self, "last_forced", 0) < 15:
            # right after he called me: this is the rest of his request (he paused), never judge it
            self._mark(now)
            self.send(f"(sigue lo que te acaba de pedir) {text}")
            return
        if label == "él?" and sc >= 0.82 and now - self.last_int < 40 and not self.busy(strict=False):
            # ongoing conversation with him: no judge, send right away (lower latency). Does NOT extend the
            # window: otherwise, talking with someone else in the room kept everything flowing to me forever
            self.send(f"(ambiente) {self._with_before(text)}")
            return
        # skip the judge on 2nd-person words only if he is not chatting with someone else right now
        # ("te he dicho", "¿sabes?" to his mother kept reaching me)
        if label == "él?" and sc >= 0.82 and DIRECT.search(text) and not self.busy(strict=False) \
                and now - getattr(self, "last_reject", 0) > 90:
            # clearly talking to me (2nd person / about me): skip the judge, ~4 s faster
            self._mark(now)
            self.send(f"(ambiente) {self._with_before(text)}")
            return
        if self.busy(strict=label != "él?") or (label != "él?" and now - self.last_int < COOLDOWN):
            return
        ctx = "\n".join(f"[{time.strftime('%H:%M:%S', time.localtime(a))}] {b}: {c}" for a, b, c in self.hist)
        prompt = f"Conversación reciente:\n{ctx}\n\nÚLTIMA frase: [{label}] {text}"
        try:
            out = subprocess.run(["claude", "-p", "--model", "haiku", "--setting-sources", "", "--strict-mcp-config",
                                  "--tools", "", "--system-prompt", JUDGE], input=prompt,
                                 capture_output=True, text=True, timeout=25, cwd="/tmp").stdout
            d = json.loads(re.search(r"\{.*\}", out, re.S).group(0))
        except Exception as e:
            self._log(f"juez falló {e!r}"); return
        self._log(f"juez: {d}")
        if not d.get("intervenir"):
            self.last_reject = time.time()
        if d.get("intervenir") and time.time() - t < 20 and not self.busy(strict=False):
            self._mark(time.time())
            # send only what he said; someone else's question only when it is what triggered this
            if label == "él?":
                self.send(f"(ambiente) {self._with_before(text)}")
            else:
                self.send(f"(ambiente, otra persona le pregunta a Guillermo) {text}")
