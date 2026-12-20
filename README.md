# Kairo · asistente de voz personal

Kairo es mi asistente de voz: le hablo desde el iPhone o desde los auriculares, en cualquier sitio, y me contesta por voz. Además puede hacer tareas en mi ordenador. El objetivo final es llevarlo en unas gafas con cámara, al estilo de un asistente de película, pero con infraestructura propia.

El nombre viene del griego *kairós*, «el momento justo», porque el asistente escucha y solo interviene cuando toca.

> Proyecto personal de Jose Guillermo Mendoza Gonzales (2.º SMR, Madrid), desarrollado en diciembre de 2026 con desarrollo asistido por IA (Claude Code). Diseñé la arquitectura, probé cada parte a diario y puedo explicar cómo funciona todo.

## Qué hace

- **App nativa de iPhone (SwiftUI).** Detecta cuándo hablo y sigue escuchando con la pantalla bloqueada. Muestra el historial de la conversación.
- **Respuesta inmediata.** El servidor contesta enseguida con un «te he oído» y sigue trabajando en segundo plano; la app va preguntando hasta tener la respuesta final.
- **Transcripción local.** Usa Whisper (whisper.cpp) con el modelo siempre cargado y tarda unos 1,5 s.
- **Cerebro de IA.** Usa un agente con sesión persistente. Si no hay internet, cambia a un modelo local (Qwen 9B con MLX).
- **Red privada.** Funciona con Tailscale, token compartido y reglas ACL: solo el iPhone puede llegar al puerto del servidor.
- **Asistente para el ordenador** (`mac-voice/`). Usa una palabra de activación y verifica mi voz con sherpa-onnx. Un filtro con IA decide si una frase va dirigida al asistente o es una conversación de la habitación.

## Arquitectura

```mermaid
flowchart LR
  A[iPhone · app Kairo<br/>SwiftUI + VAD] -- "WAV por Tailscale<br/>X-Jarvis-Token" --> B[Servidor Python<br/>jarvis_server.py]
  B --> C[Whisper local<br/>whisper-server]
  B --> D{¿Hay internet?}
  D -- sí --> E[Agente de IA<br/>sesión persistente]
  D -- no --> F[LLM local<br/>Qwen 9B · MLX]
  E --> G[Voz sintetizada]
  F --> G
  G -- "202 «te he oído» + /result/id" --> A
```

## Endpoints del servidor

| Ruta | Para qué |
|---|---|
| `POST /talk` | Recibe el audio y responde con un 202 de acuse y el id del trabajo. |
| `GET /result/<id>` | Devuelve 202 mientras piensa y 200 con el WAV de la respuesta cuando termina. |
| `GET /history` | Devuelve la conversación en JSON para la app. |
| `POST /photo` | Recibe una foto para que el asistente la vea. |

## Cómo ponerlo en marcha

1. En el Mac: `python3 server/jarvis_server.py`, con `token.txt` junto al script y whisper-server instalado.
2. En el iPhone: copia `ios/Kairo/Secrets.example.swift` como `Secrets.swift`, pega el token y compila con Xcode.
3. Pon los dos dispositivos en la misma red de Tailscale y escribe la IP del Mac en la app.

## Qué aprendí

- Medir antes de optimizar: los logs con el tiempo de cada fase mostraron que la transcripción chocaba de puerto con el modelo local.
- La latencia percibida importa más que la real, y por eso existe el acuse inmediato.
- Con el micrófono en una habitación con tele o con otras personas, la detección de mi voz y el filtro con IA evitan que el asistente se active solo.

## Próximos pasos

- Probar con gafas con cámara para que el asistente vea lo que veo.
- Crear un modo de salud que use datos de pulso para avisar de anomalías.
