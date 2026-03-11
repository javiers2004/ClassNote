# 🎓 ClassNote

> Graba, transcribe y organiza tus clases universitarias con IA — todo en local, sin internet, sin suscripciones.

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![PyQt6](https://img.shields.io/badge/UI-PyQt6-green)
![Whisper](https://img.shields.io/badge/AI-Whisper_small-orange)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey?logo=windows)
![License](https://img.shields.io/badge/License-MIT-purple)

---

## ¿Qué es ClassNote?

ClassNote es una aplicación de escritorio para Windows que graba el audio de tus clases en tiempo real y lo transcribe automáticamente usando **Faster Whisper** (modelo `small`, int8). Todo corre en tu ordenador — sin datos en la nube, sin cuenta, sin coste.

---

## ✨ Funcionalidades

| Función | Descripción |
|---|---|
| 🎙️ Grabación en tiempo real | Graba el audio del micrófono por chunks de 8 segundos |
| 📝 Transcripción en directo | Whisper transcribe cada chunk mientras grabas |
| 🗜️ Compresión automática | Guarda el audio en **FLAC** (~50% menos que WAV) |
| 📚 Biblioteca organizada | Sesiones agrupadas por asignatura con fecha y hora |
| ▶️ Reproductor integrado | Reproduce el audio de cualquier sesión guardada |
| 📂 Transcribir archivos | Sube un archivo de audio existente y transfíerelo a texto |
| ✏️ Renombrar y mover | Organiza sesiones y asignaturas desde la propia app |
| 🗑️ Eliminar sesiones | Borra sesión incluso mientras se reproduce el audio |

---

## 🖥️ Capturas

> *Pestaña de grabación — Biblioteca — Reproductor*

---

## 🚀 Instalación

### Requisitos
- Windows 10/11 (64-bit)
- Python 3.12
- Micrófono

### 1. Clona el repositorio
```bash
git clone https://github.com/tuusuario/classnote.git
cd classnote
```

### 2. Instala las dependencias
```bash
pip install faster-whisper PyQt6 sounddevice soundfile numpy
```

### 3. Ejecuta la aplicación
```bash
python main.py
```

> La primera vez tardará ~10 segundos en cargar el modelo Whisper. Las siguientes arranca en 3s.

---

## 📦 Compilar como .exe (opcional)

Si quieres distribuirlo sin necesitar Python instalado:

```bash
pip install pyinstaller

pyinstaller --onedir --windowed --name ClassNote ^
  --collect-all faster_whisper ^
  --collect-all ctranslate2 ^
  --collect-binaries ctranslate2 ^
  --collect-all soundfile ^
  --collect-all tokenizers ^
  --collect-all huggingface_hub ^
  --hidden-import sounddevice ^
  --hidden-import PyQt6.QtMultimedia ^
  main.py
```

El ejecutable quedará en `dist/ClassNote/ClassNote.exe`.

> ⚠️ La carpeta `_internal/` debe estar siempre junto al `.exe`.

---

## 🧠 Modelo de IA

ClassNote usa **[Faster Whisper](https://github.com/SYSTRAN/faster-whisper)** con el modelo `small` en cuantización `int8`:

| Parámetro | Valor |
|---|---|
| Modelo | `small` (244M parámetros) |
| Cuantización | `int8` (CPU optimizado) |
| Idioma | Español (`es`) |
| VAD filter | ✅ Activado (ignora silencio) |
| Beam size | 5 |
| Chunk size | 8 segundos |

El modelo se descarga automáticamente de HuggingFace en el primer arranque (~470 MB).

---

## 📁 Estructura del proyecto

```
ClassNote/
├── main.py                     # Aplicación completa
├── data/
│   └── recordings/
│       └── {Asignatura}/
│           └── {YYYY-MM-DD_HH-MM}/
│               ├── audio.flac      # Audio comprimido
│               └── transcript.txt  # Transcripción
└── temp/                       # Chunks temporales (se limpian al salir)
```

---

## 🔧 Dependencias principales

```
faster-whisper    # Transcripción con Whisper optimizado
PyQt6             # Interfaz gráfica
sounddevice       # Captura de audio del micrófono
soundfile         # Compresión FLAC
numpy             # Procesado de audio
```

---

## 💡 Consejos de uso

- **Micrófono externo**: mejora notablemente la calidad de transcripción. Puedes usar tu iPhone como micrófono vía WiFi con apps como [WO Mic](https://wolicheng.com/womic/) o [EZ Mic](https://ezmicapp.com/).
- **Campo "Tema"**: rellénalo con el tema de la clase (ej: *"transformers en NLP"*) para que Whisper contextualice mejor la transcripción.
- **Modo solo audio / solo transcripción**: desde la pestaña de grabación puedes elegir guardar solo el audio, solo el texto, o ambos.

---

## 📄 Licencia

MIT © 2026 — Javier Santamaría
