#!/usr/bin/env python3
import sys
import os
import traceback
import queue
import wave
import json
import threading
from datetime import datetime
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
#  LOG ULTRA-DETALLADO — cada acción queda registrada
# ─────────────────────────────────────────────────────────────────────────────
# Cuando se ejecuta como .exe (PyInstaller), usar la carpeta del ejecutable
# Cuando se ejecuta como .py, usar la carpeta del script
if getattr(sys, "frozen", False):
    _HERE = os.path.dirname(sys.executable)
else:
    _HERE = os.path.dirname(os.path.abspath(__file__))
_SLOG = os.path.join(_HERE, "startup.log")

def _log(msg):
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"[{ts}] {msg}"
    with open(_SLOG, "a", encoding="utf-8") as _f:
        _f.write(line + "\n")
    print(line, flush=True)

# Borrar log anterior al iniciar
with open(_SLOG, "w", encoding="utf-8") as _f:
    _f.write("")

_log("=" * 60)
_log(f"Python: {sys.version}")
_log(f"Exe: {sys.executable}")
_log(f"CWD: {os.getcwd()}")

def _excepthook(exctype, value, tb):
    text = "".join(traceback.format_exception(exctype, value, tb))
    _log(f"!!! EXCEPCION NO CAPTURADA:\n{text}")
    sys.__excepthook__(exctype, value, tb)
sys.excepthook = _excepthook

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
WHISPER_MODEL_SIZE = "small"
CHUNK_SECS         = 8 

# ─────────────────────────────────────────────────────────────────────────────
#  PASO 1 — Cargar Whisper ANTES de Qt
# ─────────────────────────────────────────────────────────────────────────────
_log(">>> PASO 1: Importando faster_whisper...")
try:
    from faster_whisper import WhisperModel
    _log("    faster_whisper importado OK")
except Exception:
    _log("!!! FATAL importando faster_whisper:\n" + traceback.format_exc())
    sys.exit(1)

_log(f">>> Cargando WhisperModel('{WHISPER_MODEL_SIZE}', cpu, int8)...")
try:
    WHISPER_MODEL = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
    _log(f"    Modelo '{WHISPER_MODEL_SIZE}' cargado OK — tipo: {type(WHISPER_MODEL)}")
except Exception:
    _log("!!! FATAL cargando modelo:\n" + traceback.format_exc())
    sys.exit(1)

# Test rápido del modelo con audio sintético
_log(">>> Test rápido del modelo con audio de silencio...")
try:
    import numpy as np
    _test_path = Path(_HERE) / "temp" / "_test_silence.wav"
    _test_path.parent.mkdir(parents=True, exist_ok=True)
    _silent = np.zeros(16000 * 2, dtype=np.int16)  # 2 segundos de silencio
    with wave.open(str(_test_path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
        wf.writeframes(_silent.tobytes())
    segs, info = WHISPER_MODEL.transcribe(str(_test_path), language="es", vad_filter=False)
    result = list(segs)
    _log(f"    Test OK — segmentos: {len(result)}, idioma detectado: {info.language}")
    _test_path.unlink(missing_ok=True)
except Exception:
    _log("!!! Test del modelo falló:\n" + traceback.format_exc())

# ─────────────────────────────────────────────────────────────────────────────
#  PASO 2 — Qt
# ─────────────────────────────────────────────────────────────────────────────
_log(">>> PASO 2: Importando PyQt6...")
try:
    from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QUrl
    from PyQt6.QtMultimedia import QMediaPlayer, QAudioOutput
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QPushButton, QLabel, QLineEdit, QListWidget, QTextEdit, QMessageBox,
        QTabWidget, QStatusBar, QDialog, QListWidgetItem, QFrame, QSlider,
        QMenu, QInputDialog, QAbstractItemView, QFileDialog, QProgressBar
    )
    _log("    PyQt6 importado OK")
except Exception:
    _log("!!! FATAL importando PyQt6:\n" + traceback.format_exc())
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(_HERE) / "data" / "recordings"
TEMP_DIR    = Path(_HERE) / "temp"
LOG_FILE    = Path(_HERE) / "error.log"
SAMPLE_RATE = 16000
CHANNELS    = 1

BASE_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
_log(f"    BASE_DIR: {BASE_DIR}")
_log(f"    TEMP_DIR: {TEMP_DIR}")

# ─────────────────────────────────────────────────────────────────────────────
#  QSS
# ─────────────────────────────────────────────────────────────────────────────
QSS = """
QMainWindow, QWidget {
    background-color: #0d1117; color: #e6edf3;
    font-family: 'Segoe UI', Arial; font-size: 13px;
}
QTabWidget::pane { border: 1px solid #30363d; background-color: #0d1117; }
QTabBar::tab {
    background-color: #161b22; color: #8b949e;
    padding: 10px 28px; border: 1px solid #30363d;
    border-bottom: none; border-radius: 6px 6px 0 0; margin-right: 2px;
}
QTabBar::tab:selected { background-color: #1f6feb; color: #ffffff; }
QTabBar::tab:hover:!selected { background-color: #21262d; color: #e6edf3; }
QLineEdit {
    background-color: #161b22; border: 1px solid #30363d;
    border-radius: 8px; padding: 10px 14px; color: #e6edf3; font-size: 14px;
}
QLineEdit:focus { border: 1px solid #1f6feb; }
QPushButton {
    background-color: #21262d; color: #8b949e;
    border: 1px solid #30363d; border-radius: 8px;
    padding: 12px 20px; font-size: 13px; font-weight: bold;
}
QPushButton:hover:enabled { background-color: #30363d; color: #e6edf3; }
QPushButton:disabled { background-color: #161b22; color: #484f58; border-color: #21262d; }
QPushButton#startBtn { background-color: #1a7f37; color: #fff; border-color: #2ea043; }
QPushButton#startBtn:hover:enabled { background-color: #2ea043; }
QPushButton#startBtn:disabled { background-color: #1a2b1a; color: #484f58; }
QPushButton#stopBtn { background-color: #b62324; color: #fff; border-color: #da3633; }
QPushButton#stopBtn:hover:enabled { background-color: #da3633; }
QPushButton#stopBtn:disabled { background-color: #2b1a1a; color: #484f58; }
QPushButton#liveBtn { background-color: #1f6feb; color: #fff; border-color: #388bfd; }
QPushButton#liveBtn:hover:enabled { background-color: #388bfd; }
QPushButton#liveBtn:disabled { background-color: #1a1a2b; color: #484f58; }
QPushButton#liveBtnActive {
    background-color: #6e40c9; color: #fff; border-color: #8957e5;
    border-radius: 8px; padding: 12px 20px; font-size: 13px; font-weight: bold;
}
QPushButton#liveBtnActive:hover { background-color: #8957e5; }
QTextEdit {
    background-color: #161b22; border: 1px solid #30363d;
    border-radius: 8px; padding: 10px; color: #e6edf3;
    font-family: 'Consolas', monospace; font-size: 13px;
}
QListWidget {
    background-color: #161b22; border: 1px solid #30363d;
    border-radius: 8px; color: #e6edf3; padding: 4px;
}
QListWidget::item { padding: 8px 12px; border-radius: 4px; }
QListWidget::item:hover { background-color: #21262d; }
QListWidget::item:selected { background-color: #1f6feb; color: #fff; }
QStatusBar { background-color: #161b22; color: #8b949e; border-top: 1px solid #30363d; }
QFrame#card { background-color: #161b22; border: 1px solid #30363d; border-radius: 10px; }
QLabel#timerLabel {
    color: #39d353; font-size: 54px; font-weight: bold;
    font-family: 'Consolas', monospace; letter-spacing: 4px;
}
QLabel#sectionTitle { color: #8b949e; font-size: 11px; font-weight: bold; letter-spacing: 1.5px; }
QLabel#hint { color: #484f58; font-size: 11px; }
QDialog { background-color: #0d1117; color: #e6edf3; }
"""

# ─────────────────────────────────────────────────────────────────────────────
#  WORKER — Grabación de audio (QThread, solo I/O)
# ─────────────────────────────────────────────────────────────────────────────
class AudioRecorder(QThread):
    chunk_ready    = pyqtSignal(str)
    status_changed = pyqtSignal(str)
    error          = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._running = False
        self._frames  = []
        self._lock    = threading.Lock()

    def run(self):
        _log("    [AudioRecorder] Hilo iniciado")
        try:
            import sounddevice as sd
            _log(f"    [AudioRecorder] sounddevice {sd.__version__} OK")
            _log(f"    [AudioRecorder] Dispositivos: {sd.query_devices(kind='input')}")

            self._running = True
            self.status_changed.emit("recording")
            block_size = SAMPLE_RATE * CHUNK_SECS
            _log(f"    [AudioRecorder] block_size={block_size} samples ({CHUNK_SECS}s)")

            chunk_count = [0]

            def callback(indata, frames, time, status):
                if not self._running:
                    return
                if status:
                    _log(f"    [AudioRecorder] callback status warning: {status}")
                with self._lock:
                    self._frames.append(indata.copy())
                    total = sum(len(f) for f in self._frames)
                    if total >= block_size:
                        audio = np.concatenate(self._frames, axis=0)
                        self._frames = []
                        chunk_count[0] += 1
                        p = TEMP_DIR / f"chunk_{datetime.now().strftime('%H%M%S_%f')}.wav"
                        self._save_wav(p, audio)
                        size_kb = p.stat().st_size // 1024
                        _log(f"    [AudioRecorder] Chunk #{chunk_count[0]} listo: {p.name} ({size_kb}KB, {len(audio)} samples)")
                        self.chunk_ready.emit(str(p))

            with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS,
                                dtype="int16", callback=callback):
                _log("    [AudioRecorder] InputStream abierto — grabando...")
                while self._running:
                    sd.sleep(200)

            _log("    [AudioRecorder] Bucle terminado — flushing frames restantes")
            with self._lock:
                if self._frames:
                    audio = np.concatenate(self._frames, axis=0)
                    self._frames = []
                    chunk_count[0] += 1
                    p = TEMP_DIR / f"chunk_{datetime.now().strftime('%H%M%S_%f')}.wav"
                    self._save_wav(p, audio)
                    _log(f"    [AudioRecorder] Chunk final #{chunk_count[0]}: {p.name}")
                    self.chunk_ready.emit(str(p))
                else:
                    _log("    [AudioRecorder] No hay frames restantes")

        except Exception:
            err = traceback.format_exc()
            _log(f"    [AudioRecorder] !!! EXCEPCION:\n{err}")
            self.error.emit(err)
        finally:
            _log("    [AudioRecorder] finally — emitiendo 'stopped'")
            self.status_changed.emit("stopped")
            _log("    [AudioRecorder] Hilo finalizado")

    def _save_wav(self, path, audio):
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(CHANNELS); wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE); wf.writeframes(audio.tobytes())

    def stop(self):
        _log("    [AudioRecorder] stop() llamado")
        self._running = False


# ─────────────────────────────────────────────────────────────────────────────
#  WORKER — Transcripción (threading.Thread, evita conflicto CTranslate2+QThread)
# ─────────────────────────────────────────────────────────────────────────────
class TranscriptionWorker:
    def __init__(self, audio_queue, result_queue, transcript_path, initial_prompt):
        self.audio_queue     = audio_queue
        self.result_queue    = result_queue
        self.transcript_path = transcript_path
        self.initial_prompt  = initial_prompt
        self._running        = True
        self._accumulated    = []
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="TranscriptionWorker")

    def start(self):
        _log("    [TranscriptionWorker] start() llamado")
        self._thread.start()
        _log(f"    [TranscriptionWorker] hilo arrancado, alive={self._thread.is_alive()}")

    def stop(self):
        _log("    [TranscriptionWorker] stop() llamado")
        self._running = False

    def join(self, timeout=None):
        _log(f"    [TranscriptionWorker] join(timeout={timeout})")
        self._thread.join(timeout=timeout)
        _log(f"    [TranscriptionWorker] join terminado, alive={self._thread.is_alive()}")

    def is_alive(self):
        return self._thread.is_alive()

    def _run(self):
        _log("    [TranscriptionWorker] _run() iniciado")
        self.result_queue.put(("status", "transcribing"))
        chunks_processed = 0

        while self._running or not self.audio_queue.empty():
            _log(f"    [TranscriptionWorker] Esperando chunk (running={self._running}, qsize={self.audio_queue.qsize()})...")
            try:
                chunk_path = self.audio_queue.get(timeout=1.0)
                _log(f"    [TranscriptionWorker] Chunk recibido: {chunk_path}")
            except queue.Empty:
                _log("    [TranscriptionWorker] Timeout en get() — no hay chunks aún")
                continue

            # Verificar que el archivo existe y tiene tamaño
            cp = Path(chunk_path)
            if not cp.exists():
                _log(f"    [TranscriptionWorker] !!! Archivo no existe: {chunk_path}")
                continue
            size = cp.stat().st_size
            _log(f"    [TranscriptionWorker] Archivo OK: {size} bytes")

            # Intentar transcripción
            for attempt in range(1, 3):
                _log(f"    [TranscriptionWorker] Transcribiendo intento {attempt}...")
                try:
                    prompt = self.initial_prompt
                    if self._accumulated:
                        last = " ".join(self._accumulated[-2:])
                        prompt = last[-300:] if len(last) > 300 else last

                    _log(f"    [TranscriptionWorker] Llamando WHISPER_MODEL.transcribe()...")
                    _log(f"    [TranscriptionWorker] params: language=es, beam_size=5, vad_filter=True")

                    segments, info = WHISPER_MODEL.transcribe(
                        str(chunk_path),
                        language="es",
                        beam_size=5,
                        temperature=0.0,
                        condition_on_previous_text=True,
                        vad_filter=True,
                        initial_prompt=prompt,
                    )
                    _log("    [TranscriptionWorker] transcribe() devolvió generador — materializando segmentos...")

                    parts = []
                    seg_count = 0
                    for seg in segments:
                        seg_count += 1
                        parts.append(seg.text.strip())
                        _log(f"    [TranscriptionWorker]   seg {seg_count}: [{seg.start:.1f}s-{seg.end:.1f}s] '{seg.text.strip()[:60]}'")

                    text = " ".join(parts).strip()
                    _log(f"    [TranscriptionWorker] Texto final ({len(text)} chars): '{text[:120]}'")
                    _log(f"    [TranscriptionWorker] Idioma detectado: {info.language} ({info.language_probability:.2f})")

                    if text:
                        self._accumulated.append(text)
                        full = "\n\n".join(self._accumulated)
                        self.transcript_path.write_text(full, encoding="utf-8")
                        self.result_queue.put(("text", full))
                        _log(f"    [TranscriptionWorker] Texto guardado en {self.transcript_path}")
                    else:
                        _log("    [TranscriptionWorker] Texto vacío (silencio o VAD filtró todo)")

                    chunks_processed += 1
                    self.result_queue.put(("chunk_done", chunks_processed))

                    # NO borramos el chunk aquí — _save_session los combina en audio.wav primero
                    break  # éxito

                except Exception:
                    err = traceback.format_exc()
                    _log(f"    [TranscriptionWorker] !!! ERROR intento {attempt}:\n{err}")
                    if attempt == 2:
                        self.result_queue.put(("error", err))

        _log(f"    [TranscriptionWorker] Bucle terminado. Chunks procesados: {chunks_processed}")
        self.result_queue.put(("status", "done"))
        _log("    [TranscriptionWorker] _run() finalizado")


# ─────────────────────────────────────────────────────────────────────────────
#  DIÁLOGO — Transcripción en directo (toggle)
# ─────────────────────────────────────────────────────────────────────────────
class LiveTranscriptDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Transcripción en Directo")
        self.resize(750, 520)
        layout = QVBoxLayout(self)
        hdr = QLabel("🔴  Transcripción en Directo")
        hdr.setStyleSheet("font-size:16px;font-weight:bold;color:#da3633;padding:8px 0;")
        layout.addWidget(hdr)
        self.chunks_lbl = QLabel("Fragmentos: 0")
        self.chunks_lbl.setObjectName("hint")
        layout.addWidget(self.chunks_lbl)
        self.text_area = QTextEdit()
        self.text_area.setReadOnly(True)
        layout.addWidget(self.text_area)

    def update_text(self, text):
        self.text_area.setPlainText(text)
        self.text_area.verticalScrollBar().setValue(
            self.text_area.verticalScrollBar().maximum())

    def update_chunks(self, n):
        self.chunks_lbl.setText(f"Fragmentos transcritos: {n}")


# ─────────────────────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────────────────────
class RecordTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setSpacing(14); layout.setContentsMargins(24,24,24,24)

        card_s = QFrame(); card_s.setObjectName("card")
        sl = QVBoxLayout(card_s); sl.setSpacing(8); sl.setContentsMargins(16,16,16,16)
        sl.addWidget(self._lbl("ASIGNATURA"))
        self.subject_input = QLineEdit()
        self.subject_input.setPlaceholderText("Ej: Matematicas, Física, Historia del Arte…")
        sl.addWidget(self.subject_input)
        layout.addWidget(card_s)

        card_c = QFrame(); card_c.setObjectName("card")
        cl = QVBoxLayout(card_c); cl.setSpacing(8); cl.setContentsMargins(16,16,16,16)
        cl.addWidget(self._lbl("TEMA (opcional — mejora la transcripción)"))
        self.context_input = QLineEdit()
        self.context_input.setPlaceholderText("Ej: álgebra lineal, transformaciones lineales…")
        cl.addWidget(self.context_input)
        layout.addWidget(card_c)

        # ── Modo de grabación ──────────────────────────────────────────────
        card_m = QFrame(); card_m.setObjectName("card")
        ml = QVBoxLayout(card_m); ml.setSpacing(10); ml.setContentsMargins(16,14,16,14)
        ml.addWidget(self._lbl("MODO DE GRABACIÓN"))
        from PyQt6.QtWidgets import QButtonGroup, QRadioButton
        self._mode_group = QButtonGroup(self)
        modes_layout = QHBoxLayout(); modes_layout.setSpacing(12)
        mode_styles = [
            ("🎙 + ✍  Audio y Transcripción", "both"),
            ("🎙  Solo Audio",                 "audio"),
            ("✍  Solo Transcripción",          "transcript"),
        ]
        self.mode_btns = {}
        for label, key in mode_styles:
            rb = QRadioButton(label)
            rb.setStyleSheet("""
                QRadioButton { color: #8b949e; font-size: 13px; spacing: 8px; }
                QRadioButton:checked { color: #e6edf3; font-weight: bold; }
                QRadioButton::indicator { width: 16px; height: 16px; border-radius: 8px;
                    border: 2px solid #30363d; background: #161b22; }
                QRadioButton::indicator:checked { border: 2px solid #1f6feb;
                    background: #1f6feb; }
                QRadioButton::indicator:hover { border: 2px solid #388bfd; }
            """)
            self._mode_group.addButton(rb)
            modes_layout.addWidget(rb)
            self.mode_btns[key] = rb
        self.mode_btns["both"].setChecked(True)
        ml.addLayout(modes_layout)
        layout.addWidget(card_m)

        card_t = QFrame(); card_t.setObjectName("card")
        tl = QVBoxLayout(card_t)
        tl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tl.setContentsMargins(16,20,16,20); tl.setSpacing(8)
        self.status_label = QLabel("⬤  En espera")
        self.status_label.setObjectName("statusDot")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.timer_label = QLabel("00 : 00 : 00")
        self.timer_label.setObjectName("timerLabel")
        self.timer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.trans_hint = QLabel("")
        self.trans_hint.setObjectName("hint")
        self.trans_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tl.addWidget(self.status_label)
        tl.addWidget(self.timer_label)
        tl.addWidget(self.trans_hint)
        layout.addWidget(card_t)

        btn_row = QHBoxLayout()
        self.start_btn = QPushButton("▶  Iniciar Grabación")
        self.start_btn.setObjectName("startBtn")
        self.stop_btn  = QPushButton("◼  Detener y Guardar")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        btn_row.addWidget(self.start_btn); btn_row.addWidget(self.stop_btn)
        layout.addLayout(btn_row)

        self.live_btn = QPushButton("👁  Ver Transcripción en Directo")
        self.live_btn.setObjectName("liveBtn")
        self.live_btn.setEnabled(False)
        layout.addWidget(self.live_btn)
        layout.addStretch()

    def recording_mode(self):
        """Devuelve: 'both' | 'audio' | 'transcript'"""
        for key, btn in self.mode_btns.items():
            if btn.isChecked():
                return key
        return "both"

    @staticmethod
    def _lbl(text):
        l = QLabel(text); l.setObjectName("sectionTitle"); return l


# ─────────────────────────────────────────────────────────────────────────────
#  WORKER — Transcribir archivo de audio completo (threading.Thread)
# ─────────────────────────────────────────────────────────────────────────────
class FileTranscriptionWorker:
    def __init__(self, file_path: str, result_queue: queue.Queue, initial_prompt: str = ""):
        self.file_path      = file_path
        self.result_queue   = result_queue
        self.initial_prompt = initial_prompt
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="FileTranscriptionWorker")

    def start(self):
        self._thread.start()

    def is_alive(self):
        return self._thread.is_alive()

    def _run(self):
        _log(f"    [FileTranscriber] Iniciando: {self.file_path}")
        self.result_queue.put(("status", "transcribing"))
        try:
            segments, info = WHISPER_MODEL.transcribe(
                self.file_path,
                language                   = "es",
                beam_size                  = 5,
                temperature                = 0.0,
                condition_on_previous_text = True,
                vad_filter                 = True,
                initial_prompt             = self.initial_prompt or
                    "Transcripción de una ponencia universitaria en español.",
            )
            _log(f"    [FileTranscriber] Idioma detectado: {info.language} ({info.language_probability:.2f})")
            parts = []
            for i, seg in enumerate(segments):
                parts.append(seg.text.strip())
                # Enviar progreso cada 5 segmentos
                if (i + 1) % 5 == 0:
                    self.result_queue.put(("partial", " ".join(parts)))
                _log(f"    [FileTranscriber] seg {i+1}: [{seg.start:.1f}s] {seg.text.strip()[:60]}")

            full_text = " ".join(parts).strip()
            self.result_queue.put(("done", full_text))
            _log(f"    [FileTranscriber] Completado: {len(full_text)} chars")
        except Exception:
            err = traceback.format_exc()
            _log("    [FileTranscriber] ERROR:\n" + err)
            self.result_queue.put(("error", err))


class AudioPlayerWidget(QWidget):
    """Reproductor de audio embebido en la biblioteca."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._dragging = False
        self._setup_ui()
        self._init_player()

    def _init_player(self):
        """Crea (o re-crea) el QMediaPlayer. Re-crearlo es la única forma
        fiable de liberar el handle de archivo en Windows."""
        self._player    = QMediaPlayer()
        self._audio_out = QAudioOutput()
        self._player.setAudioOutput(self._audio_out)
        self._audio_out.setVolume(1.0)
        self._player.playbackStateChanged.connect(self._on_state_changed)
        self._player.positionChanged.connect(self._on_position)
        self._player.durationChanged.connect(self._on_duration)
        self._player.errorOccurred.connect(self._on_error)

    def release_file(self):
        """Para la reproducción y destruye el QMediaPlayer para liberar
        el handle de Windows antes de eliminar o renombrar el archivo."""
        try:
            self._player.stop()
            self._player.setSource(QUrl())
            self._player.deleteLater()          # programa destrucción Qt
            QApplication.processEvents()        # procesa la destrucción ahora
        except Exception:
            pass
        self._init_player()                     # player limpio y listo
        self.slider.setRange(0, 0)
        self.slider.setValue(0)
        self.time_lbl.setText("00:00 / 00:00")
        self.play_btn.setText("▶  Play")
        self.play_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.file_lbl.setText("Sin audio cargado")

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(6); layout.setContentsMargins(0, 8, 0, 0)

        # Nombre del archivo
        self.file_lbl = QLabel("Sin audio cargado")
        self.file_lbl.setObjectName("hint")
        layout.addWidget(self.file_lbl)

        # Slider de progreso
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.sliderPressed.connect(lambda: setattr(self, "_dragging", True))
        self.slider.sliderReleased.connect(self._seek)
        self.slider.setStyleSheet("""
            QSlider::groove:horizontal {
                background: #21262d; height: 4px; border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #1f6feb; height: 4px; border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #e6edf3; width: 12px; height: 12px;
                margin: -4px 0; border-radius: 6px;
            }
        """)
        layout.addWidget(self.slider)

        # Controles + tiempo
        ctrl = QHBoxLayout()
        self.play_btn = QPushButton("▶  Play")
        self.play_btn.setObjectName("startBtn")
        self.play_btn.setFixedHeight(38)
        self.play_btn.clicked.connect(self._toggle_play)
        self.play_btn.setEnabled(False)

        self.stop_btn = QPushButton("◼  Stop")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setFixedHeight(38)
        self.stop_btn.clicked.connect(self._stop)
        self.stop_btn.setEnabled(False)

        self.time_lbl = QLabel("00:00 / 00:00")
        self.time_lbl.setObjectName("hint")
        self.time_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        ctrl.addWidget(self.play_btn)
        ctrl.addWidget(self.stop_btn)
        ctrl.addStretch()
        ctrl.addWidget(self.time_lbl)
        layout.addLayout(ctrl)

    def load(self, path: str):
        from PyQt6.QtCore import QUrl
        self._player.stop()
        self._player.setSource(QUrl.fromLocalFile(path))
        self.file_lbl.setText(f"🎵  {Path(path).name}")
        self.play_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        _log(f"    [AudioPlayer] Cargado: {path}")

    def _toggle_play(self):
        from PyQt6.QtMultimedia import QMediaPlayer as MP
        if self._player.playbackState() == MP.PlaybackState.PlayingState:
            self._player.pause()
            self.play_btn.setText("▶  Play")
        else:
            self._player.play()
            self.play_btn.setText("⏸  Pausa")

    def _stop(self):
        self._player.stop()
        self.play_btn.setText("▶  Play")

    def _seek(self):
        self._dragging = False
        self._player.setPosition(self.slider.value())

    def _on_state_changed(self, state):
        from PyQt6.QtMultimedia import QMediaPlayer as MP
        if state == MP.PlaybackState.StoppedState:
            self.play_btn.setText("▶  Play")

    def _on_position(self, ms):
        if not self._dragging:
            self.slider.setValue(ms)
        total = self._player.duration()
        self.time_lbl.setText(f"{self._fmt(ms)} / {self._fmt(total)}")

    def _on_duration(self, ms):
        self.slider.setRange(0, ms)
        self.time_lbl.setText(f"00:00 / {self._fmt(ms)}")

    def _on_error(self, error, msg):
        _log(f"    [AudioPlayer] Error: {error} — {msg}")
        self.file_lbl.setText(f"⚠ Error al cargar audio: {msg}")

    @staticmethod
    def _fmt(ms):
        s = ms // 1000
        return f"{s // 60:02d}:{s % 60:02d}"


class LibraryTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setSpacing(12); layout.setContentsMargins(16,16,16,16)

        # ── Columna Asignaturas ───────────────────────────────────────────
        col_s = QVBoxLayout(); col_s.setSpacing(6)
        col_s.addWidget(self._lbl("ASIGNATURAS"))

        subj_toolbar = QHBoxLayout(); subj_toolbar.setSpacing(6)
        self.btn_new_subj = QPushButton("➕ Nueva")
        self.btn_new_subj.setFixedHeight(30)
        self.btn_new_subj.setStyleSheet(
            "QPushButton{background:#1a7f37;color:#fff;border:1px solid #2ea043;"
            "border-radius:6px;font-size:11px;font-weight:bold;padding:0 10px;}"
            "QPushButton:hover{background:#2ea043;}")
        self.btn_rename_subj = QPushButton("✏️ Renombrar")
        self.btn_rename_subj.setFixedHeight(30)
        self.btn_rename_subj.setEnabled(False)
        self.btn_rename_subj.setStyleSheet(
            "QPushButton{background:#21262d;color:#8b949e;border:1px solid #30363d;"
            "border-radius:6px;font-size:11px;padding:0 8px;}"
            "QPushButton:hover:enabled{background:#30363d;color:#e6edf3;}"
            "QPushButton:disabled{color:#484f58;}")
        self.btn_del_subj = QPushButton("🗑 Eliminar")
        self.btn_del_subj.setFixedHeight(30)
        self.btn_del_subj.setEnabled(False)
        self.btn_del_subj.setStyleSheet(
            "QPushButton{background:#21262d;color:#8b949e;border:1px solid #30363d;"
            "border-radius:6px;font-size:11px;padding:0 8px;}"
            "QPushButton:hover:enabled{background:#b62324;color:#fff;border-color:#da3633;}"
            "QPushButton:disabled{color:#484f58;}")
        subj_toolbar.addWidget(self.btn_new_subj)
        subj_toolbar.addWidget(self.btn_rename_subj)
        subj_toolbar.addWidget(self.btn_del_subj)
        col_s.addLayout(subj_toolbar)

        self.subject_list = QListWidget()
        self.subject_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        col_s.addWidget(self.subject_list)
        layout.addLayout(col_s, 1)

        # ── Columna Sesiones ──────────────────────────────────────────────
        col_e = QVBoxLayout(); col_e.setSpacing(6)
        col_e.addWidget(self._lbl("SESIONES"))

        sess_toolbar = QHBoxLayout(); sess_toolbar.setSpacing(6)
        self.btn_rename_sess = QPushButton("✏️ Renombrar")
        self.btn_rename_sess.setFixedHeight(30)
        self.btn_rename_sess.setEnabled(False)
        self.btn_rename_sess.setStyleSheet(
            "QPushButton{background:#21262d;color:#8b949e;border:1px solid #30363d;"
            "border-radius:6px;font-size:11px;padding:0 8px;}"
            "QPushButton:hover:enabled{background:#30363d;color:#e6edf3;}"
            "QPushButton:disabled{color:#484f58;}")
        self.btn_move_sess = QPushButton("↪️ Mover a…")
        self.btn_move_sess.setFixedHeight(30)
        self.btn_move_sess.setEnabled(False)
        self.btn_move_sess.setStyleSheet(
            "QPushButton{background:#21262d;color:#8b949e;border:1px solid #30363d;"
            "border-radius:6px;font-size:11px;padding:0 8px;}"
            "QPushButton:hover:enabled{background:#1f6feb;color:#fff;border-color:#388bfd;}"
            "QPushButton:disabled{color:#484f58;}")
        self.btn_del_sess = QPushButton("🗑 Eliminar")
        self.btn_del_sess.setFixedHeight(30)
        self.btn_del_sess.setEnabled(False)
        self.btn_del_sess.setStyleSheet(
            "QPushButton{background:#21262d;color:#8b949e;border:1px solid #30363d;"
            "border-radius:6px;font-size:11px;padding:0 8px;}"
            "QPushButton:hover:enabled{background:#b62324;color:#fff;border-color:#da3633;}"
            "QPushButton:disabled{color:#484f58;}")
        sess_toolbar.addWidget(self.btn_rename_sess)
        sess_toolbar.addWidget(self.btn_move_sess)
        sess_toolbar.addWidget(self.btn_del_sess)
        col_e.addLayout(sess_toolbar)

        self.session_list = QListWidget()
        self.session_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        col_e.addWidget(self.session_list)
        layout.addLayout(col_e, 1)

        # ── Panel derecho: reproductor + transcripción ────────────────────
        right = QVBoxLayout(); right.setSpacing(10)

        audio_card = QFrame(); audio_card.setObjectName("card")
        al = QVBoxLayout(audio_card); al.setContentsMargins(16,12,16,12)
        al.addWidget(self._lbl("REPRODUCCIÓN"))
        self.player = AudioPlayerWidget()
        al.addWidget(self.player)
        right.addWidget(audio_card)

        right.addWidget(self._lbl("TRANSCRIPCIÓN"))
        self.transcript_view = QTextEdit()
        self.transcript_view.setReadOnly(True)
        self.transcript_view.setPlaceholderText("Selecciona una sesión para ver la transcripción…")
        right.addWidget(self.transcript_view)
        layout.addLayout(right, 3)

    @staticmethod
    def _lbl(text):
        l = QLabel(text); l.setObjectName("sectionTitle"); return l


# ─────────────────────────────────────────────────────────────────────────────
#  TAB — Transcribir Audio
# ─────────────────────────────────────────────────────────────────────────────
class TranscribeTab(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setSpacing(14); layout.setContentsMargins(24, 24, 24, 24)

        # ── Selección de archivo ──────────────────────────────────────────
        card_f = QFrame(); card_f.setObjectName("card")
        fl = QVBoxLayout(card_f); fl.setSpacing(10); fl.setContentsMargins(16,16,16,16)
        fl.addWidget(self._lbl("ARCHIVO DE AUDIO"))
        file_row = QHBoxLayout(); file_row.setSpacing(10)
        self.file_label = QLineEdit()
        self.file_label.setReadOnly(True)
        self.file_label.setPlaceholderText("Ningún archivo seleccionado…")
        self.browse_btn = QPushButton("📂  Examinar")
        self.browse_btn.setFixedWidth(130)
        self.browse_btn.setStyleSheet(
            "QPushButton{background:#1f6feb;color:#fff;border:1px solid #388bfd;"
            "border-radius:8px;padding:10px 14px;font-weight:bold;}"
            "QPushButton:hover{background:#388bfd;}")
        file_row.addWidget(self.file_label)
        file_row.addWidget(self.browse_btn)
        fl.addLayout(file_row)

        hint = QLabel("Formatos soportados: WAV · MP3 · OGG · M4A · FLAC · MP4 · y más")
        hint.setObjectName("hint")
        fl.addWidget(hint)
        layout.addWidget(card_f)

        # ── Contexto opcional ─────────────────────────────────────────────
        card_c = QFrame(); card_c.setObjectName("card")
        cl = QVBoxLayout(card_c); cl.setSpacing(8); cl.setContentsMargins(16,14,16,14)
        cl.addWidget(self._lbl("TEMA DEL AUDIO (opcional — mejora la transcripción)"))
        self.context_input = QLineEdit()
        self.context_input.setPlaceholderText("Ej: medicina, derecho mercantil, cálculo diferencial…")
        cl.addWidget(self.context_input)
        layout.addWidget(card_c)

        # ── Botón transcribir + estado ────────────────────────────────────
        self.transcribe_btn = QPushButton("✍  Transcribir Audio")
        self.transcribe_btn.setObjectName("startBtn")
        self.transcribe_btn.setEnabled(False)
        self.transcribe_btn.setMinimumHeight(48)
        layout.addWidget(self.transcribe_btn)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)   # modo indeterminado (spinner)
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(5)
        layout.addWidget(self.progress_bar)

        self.status_lbl = QLabel("")
        self.status_lbl.setObjectName("hint")
        self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.status_lbl)

        # ── Resultado ─────────────────────────────────────────────────────
        result_hdr = QHBoxLayout()
        result_hdr.addWidget(self._lbl("TRANSCRIPCIÓN"))
        result_hdr.addStretch()
        self.copy_btn = QPushButton("📋  Copiar")
        self.copy_btn.setFixedHeight(28)
        self.copy_btn.setEnabled(False)
        self.copy_btn.setStyleSheet(
            "QPushButton{background:#21262d;color:#8b949e;border:1px solid #30363d;"
            "border-radius:6px;font-size:11px;padding:0 12px;}"
            "QPushButton:hover:enabled{background:#30363d;color:#e6edf3;}"
            "QPushButton:disabled{color:#484f58;}")
        self.save_btn = QPushButton("💾  Guardar .txt")
        self.save_btn.setFixedHeight(28)
        self.save_btn.setEnabled(False)
        self.save_btn.setStyleSheet(
            "QPushButton{background:#1a7f37;color:#fff;border:1px solid #2ea043;"
            "border-radius:6px;font-size:11px;padding:0 12px;font-weight:bold;}"
            "QPushButton:hover:enabled{background:#2ea043;}"
            "QPushButton:disabled{background:#1a2b1a;color:#484f58;}")
        result_hdr.addWidget(self.copy_btn)
        result_hdr.addWidget(self.save_btn)
        layout.addLayout(result_hdr)

        self.result_area = QTextEdit()
        self.result_area.setReadOnly(True)
        self.result_area.setPlaceholderText(
            "La transcripción aparecerá aquí una vez procesado el archivo…")
        layout.addWidget(self.result_area)

    @staticmethod
    def _lbl(text):
        l = QLabel(text); l.setObjectName("sectionTitle"); return l


# ─────────────────────────────────────────────────────────────────────────────
#  VENTANA PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        _log(">>> MainWindow.__init__ iniciado")
        self.setWindowTitle("🎙 LectureRecorder")
        self.resize(1100, 700)

        self.audio_recorder: AudioRecorder       | None = None
        self.transcriber:    TranscriptionWorker | None = None
        self.audio_queue   = queue.Queue()
        self.result_queue  = queue.Queue()
        self.current_session_path: Path | None = None
        self.temp_transcript = TEMP_DIR / "live_transcript.txt"
        self.chunk_paths: list[Path] = []
        self._elapsed = 0
        self.live_dialog: LiveTranscriptDialog | None = None

        _log("    Construyendo UI...")
        self._build_ui()
        _log("    UI construida")
        self._build_timers()
        _log("    Timers construidos")
        self._refresh_library()
        _log(">>> MainWindow.__init__ completado")

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(0); root.setContentsMargins(0,0,0,0)

        hdr = QWidget()
        hdr.setStyleSheet("background-color:#161b22;border-bottom:1px solid #30363d;")
        hl = QHBoxLayout(hdr); hl.setContentsMargins(20,12,20,12)
        title = QLabel("🎙  LectureRecorder")
        title.setStyleSheet("font-size:20px;font-weight:bold;color:#39d353;")
        badge = QLabel(f"✓  Whisper {WHISPER_MODEL_SIZE}")
        badge.setStyleSheet(
            "color:#39d353;font-size:11px;background:#1a2b1a;"
            "border:1px solid #2ea043;border-radius:4px;padding:3px 10px;")
        hl.addWidget(title); hl.addStretch(); hl.addWidget(badge)
        root.addWidget(hdr)

        self.tabs          = QTabWidget()
        self.record_tab    = RecordTab()
        self.lib_tab       = LibraryTab()
        self.transcribe_tab = TranscribeTab()
        self.tabs.addTab(self.record_tab,     "🎙  Grabar Ponencia")
        self.tabs.addTab(self.lib_tab,        "📚  Mis Grabaciones")
        self.tabs.addTab(self.transcribe_tab, "📤  Transcribir Audio")
        root.addWidget(self.tabs)

        self.status_bar = QStatusBar(); self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Listo para grabar.")

        self.record_tab.start_btn.clicked.connect(self._start_recording)
        self.record_tab.stop_btn.clicked.connect(self._stop_recording)
        self.record_tab.live_btn.clicked.connect(self._toggle_live)

        # Transcribir audio
        self.transcribe_tab.browse_btn.clicked.connect(self._browse_audio_file)
        self.transcribe_tab.transcribe_btn.clicked.connect(self._start_file_transcription)
        self.transcribe_tab.copy_btn.clicked.connect(self._copy_transcription)
        self.transcribe_tab.save_btn.clicked.connect(self._save_transcription_txt)

        # Biblioteca — listas
        self.lib_tab.subject_list.itemClicked.connect(self._load_sessions)
        self.lib_tab.session_list.itemClicked.connect(self._open_session)
        self.lib_tab.subject_list.currentItemChanged.connect(self._on_subject_selection)
        self.lib_tab.session_list.currentItemChanged.connect(self._on_session_selection)

        # Biblioteca — botones de asignatura
        self.lib_tab.btn_new_subj.clicked.connect(self._new_subject)
        self.lib_tab.btn_rename_subj.clicked.connect(self._rename_subject)
        self.lib_tab.btn_del_subj.clicked.connect(self._delete_subject)

        # Biblioteca — botones de sesión
        self.lib_tab.btn_rename_sess.clicked.connect(self._rename_session)
        self.lib_tab.btn_move_sess.clicked.connect(self._move_session)
        self.lib_tab.btn_del_sess.clicked.connect(self._delete_session)

        # Menús contextuales
        self.lib_tab.subject_list.customContextMenuRequested.connect(self._ctx_subject)
        self.lib_tab.session_list.customContextMenuRequested.connect(self._ctx_session)

    def _build_timers(self):
        self._clock = QTimer(self)
        self._clock.setInterval(1000)
        self._clock.timeout.connect(self._tick)

        self._poll = QTimer(self)
        self._poll.setInterval(300)
        self._poll.timeout.connect(self._poll_results)

    # ── GRABACIÓN ────────────────────────────────────────────────────────────
    def _start_recording(self):
        _log(">>> _start_recording() llamado")
        subject = self.record_tab.subject_input.text().strip()
        if not subject:
            QMessageBox.warning(self, "Falta asignatura",
                "Introduce el nombre de la asignatura."); return

        context = self.record_tab.context_input.text().strip()
        initial_prompt = (
            f"Transcripción de una ponencia universitaria en español"
            f"{' sobre ' + context if context else ''}. "
            f"El ponente habla con claridad."
        )
        _log(f"    subject='{subject}', context='{context}'")
        _log(f"    initial_prompt='{initial_prompt}'")

        session = datetime.now().strftime("%Y-%m-%d_%H-%M")
        self.current_session_path = BASE_DIR / subject / session
        self.current_session_path.mkdir(parents=True, exist_ok=True)
        self.temp_transcript.write_text("", encoding="utf-8")
        self.chunk_paths.clear()
        self.audio_queue  = queue.Queue()
        self.result_queue = queue.Queue()
        self._elapsed = 0
        _log(f"    Sesión: {self.current_session_path}")

        _log("    Creando AudioRecorder...")
        self.audio_recorder = AudioRecorder()
        self.audio_recorder.chunk_ready.connect(self._on_chunk_ready)
        self.audio_recorder.status_changed.connect(self._on_rec_status)
        self.audio_recorder.error.connect(self._on_audio_error)
        self.audio_recorder.start()
        _log("    AudioRecorder.start() llamado")

        _log("    Creando TranscriptionWorker...")
        self.transcriber = TranscriptionWorker(
            self.audio_queue, self.result_queue,
            self.temp_transcript, initial_prompt)
        self.transcriber.start()
        _log("    TranscriptionWorker.start() llamado")

        self._clock.start()
        self._poll.start()
        _log("    Timers iniciados")

        self.record_tab.start_btn.setEnabled(False)
        self.record_tab.stop_btn.setEnabled(True)
        self.record_tab.live_btn.setEnabled(True)
        self.record_tab.trans_hint.setText("⏳ Esperando primer fragmento…")
        self.status_bar.showMessage(f"Grabando ● {subject} — {session}")
        _log(">>> _start_recording() completado")

    def _on_chunk_ready(self, path: str):
        _log(f"    [SIGNAL chunk_ready] path={path}")
        self.chunk_paths.append(Path(path))
        self.audio_queue.put(path)
        _log(f"    [SIGNAL chunk_ready] audio_queue.qsize()={self.audio_queue.qsize()}")

    def _on_rec_status(self, s: str):
        _log(f"    [SIGNAL rec_status] {s}")
        cfg = {"recording":("🔴  Grabando","#da3633"), "stopped":("⬤  En espera","#8b949e")}
        text, color = cfg.get(s, ("⬤  En espera","#8b949e"))
        self.record_tab.status_label.setText(text)
        self.record_tab.status_label.setStyleSheet(f"color:{color};font-size:13px;")

    def _on_audio_error(self, err: str):
        _log(f"    [SIGNAL audio_error]:\n{err}")
        LOG_FILE.write_text(err, encoding="utf-8")
        self.status_bar.showMessage("⚠ Error de audio — ver error.log")

    def _poll_results(self):
        count = 0
        try:
            while True:
                msg_type, payload = self.result_queue.get_nowait()
                count += 1
                _log(f"    [POLL] msg_type={msg_type}, payload_preview={str(payload)[:80]}")
                if msg_type == "text":
                    if self.live_dialog and self.live_dialog.isVisible():
                        self.live_dialog.update_text(payload)
                elif msg_type == "chunk_done":
                    self.record_tab.trans_hint.setText(f"✍ Fragmentos: {payload}")
                    if self.live_dialog:
                        self.live_dialog.update_chunks(payload)
                elif msg_type == "status":
                    if payload == "done":
                        self.record_tab.trans_hint.setText("✓ Completado")
                        self.status_bar.showMessage("Transcripción completada.")
                    elif payload == "transcribing":
                        _log("    [POLL] Worker de transcripción activo")
                elif msg_type == "error":
                    _log(f"    [POLL] ERROR de transcripción:\n{payload}")
                    LOG_FILE.write_text(payload, encoding="utf-8")
                    self.status_bar.showMessage("⚠ Error en chunk — ver error.log")
        except queue.Empty:
            if count > 0:
                _log(f"    [POLL] {count} mensajes procesados esta ronda")

    def _tick(self):
        self._elapsed += 1
        h, rem = divmod(self._elapsed, 3600)
        m, s   = divmod(rem, 60)
        self.record_tab.timer_label.setText(f"{h:02d} : {m:02d} : {s:02d}")
        if self._elapsed % 10 == 0:
            _log(f"    [TICK] t={self._elapsed}s | audio_q={self.audio_queue.qsize()} | result_q={self.result_queue.qsize()}")

    def _toggle_live(self):
        _log("    [TOGGLE_LIVE] llamado")
        if self.live_dialog and self.live_dialog.isVisible():
            _log("    [TOGGLE_LIVE] cerrando diálogo")
            self.live_dialog.hide()
            self.record_tab.live_btn.setText("👁  Ver Transcripción en Directo")
            self.record_tab.live_btn.setObjectName("liveBtn")
            self.record_tab.live_btn.setStyle(self.record_tab.live_btn.style())
        else:
            _log("    [TOGGLE_LIVE] abriendo diálogo")
            if not self.live_dialog:
                self.live_dialog = LiveTranscriptDialog(self)
            if self.temp_transcript.exists():
                txt = self.temp_transcript.read_text(encoding="utf-8")
                _log(f"    [TOGGLE_LIVE] cargando transcript ({len(txt)} chars)")
                self.live_dialog.update_text(txt)
            self.live_dialog.show()
            self.live_dialog.raise_()
            self.record_tab.live_btn.setText("✕  Cerrar Transcripción")
            self.record_tab.live_btn.setObjectName("liveBtnActive")
            self.record_tab.live_btn.setStyle(self.record_tab.live_btn.style())

    def _stop_recording(self):
        _log(">>> _stop_recording() llamado")
        self._clock.stop()
        self._poll.stop()
        self.record_tab.stop_btn.setEnabled(False)
        self.record_tab.live_btn.setEnabled(False)
        self.record_tab.live_btn.setText("👁  Ver Transcripción en Directo")
        self.record_tab.live_btn.setObjectName("liveBtn")
        self.record_tab.live_btn.setStyle(self.record_tab.live_btn.style())
        self.status_bar.showMessage("Deteniendo y guardando…")

        if self.audio_recorder and self.audio_recorder.isRunning():
            _log("    Deteniendo AudioRecorder...")
            self.audio_recorder.stop()
            self.audio_recorder.wait(6000)
            _log("    AudioRecorder detenido")

        # FIX RACE: señal chunk_ready llega justo después del wait().
        # processEvents() la procesa antes de parar el worker.
        _log("    Procesando signals Qt pendientes (chunk final)...")
        QApplication.processEvents()
        import time; time.sleep(0.15)
        QApplication.processEvents()
        _log(f"    audio_queue tras flush: {self.audio_queue.qsize()} items")

        if self.transcriber and self.transcriber.is_alive():
            _log("    Deteniendo TranscriptionWorker...")
            self.transcriber.stop()
            self.transcriber.join(timeout=60)
            _log("    TranscriptionWorker detenido")

        self._poll_results()
        self._save_session()
        self.record_tab.start_btn.setEnabled(True)
        self._on_rec_status("stopped")
        self.record_tab.timer_label.setText("00 : 00 : 00")
        self.record_tab.trans_hint.setText("")
        self._refresh_library()
        _log(">>> _stop_recording() completado")

    def _save_session(self):
        _log(">>> _save_session() llamado")
        if not self.current_session_path:
            _log("    No hay sesión activa"); return

        mode = getattr(self, "_rec_mode", "both")
        _log(f"    Guardando sesión en modo: {mode}")

        # ── Audio ──────────────────────────────────────────────────────────
        if mode in ("both", "audio"):
            all_frames = []
            _log(f"    Combinando {len(self.chunk_paths)} chunks...")
            for chunk in sorted(self.chunk_paths, key=lambda p: p.name):
                if chunk.exists():
                    try:
                        with wave.open(str(chunk), "rb") as wf:
                            all_frames.append(wf.readframes(wf.getnframes()))
                        _log(f"    Chunk leído: {chunk.name}")
                    except Exception as e:
                        _log(f"    !!! Error leyendo chunk {chunk.name}: {e}")

            if all_frames:
                raw = b"".join(all_frames)
                audio_np = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

                orig_kb = len(raw) // 1024
                _log(f"    Audio raw: {orig_kb}KB")

                # PASO 1 — Guardar WAV SIEMPRE primero (datos a salvo antes de comprimir)
                wav_path = self.current_session_path / "audio.wav"
                with wave.open(str(wav_path), "wb") as wf:
                    wf.setnchannels(CHANNELS); wf.setsampwidth(2)
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(raw)
                _log(f"    audio.wav guardado: {wav_path.stat().st_size // 1024}KB")
                saved_path = wav_path

                # PASO 2 — Intentar comprimir a FLAC (lossless, ~50% ahorro)
                # OGG Vorbis omitido: causa segfault en algunas versiones de libsndfile
                # FLAC es estable y da un ahorro significativo sin riesgo de crash
                try:
                    import soundfile as sf
                    _log(f"    soundfile {sf.__version__} — intentando FLAC...")
                    flac_path = self.current_session_path / "audio.flac"
                    audio_i16 = (audio_np * 32768).astype(np.int16)
                    sf.write(str(flac_path), audio_i16, SAMPLE_RATE,
                             format="FLAC", subtype="PCM_16")
                    flac_kb = flac_path.stat().st_size // 1024
                    saving  = round((1 - flac_kb / orig_kb) * 100)
                    _log(f"    [OK] audio.flac: {flac_kb}KB (ahorro {saving}% vs WAV)")
                    # Borrar WAV ahora que FLAC es correcto
                    wav_path.unlink(missing_ok=True)
                    saved_path = flac_path
                    _log(f"    audio.wav eliminado (reemplazado por FLAC)")
                except Exception as e_flac:
                    # FLAC falló — el WAV ya está guardado, no se pierde nada
                    _log(f"    FLAC falló ({e_flac}) — manteniendo audio.wav")

                self._last_saved_audio = str(saved_path)
            else:
                _log("    !!! No se generó audio (sin chunks)")
                self._last_saved_audio = None
        else:
            _log("    Modo solo-transcripción: audio omitido")
            self._last_saved_audio = None

        for chunk in self.chunk_paths:
            try: chunk.unlink(missing_ok=True)
            except Exception: pass

        # ── Transcripción ──────────────────────────────────────────────────
        if mode in ("both", "transcript"):
            final_txt = self.current_session_path / "transcript.txt"
            if self.temp_transcript.exists():
                content = self.temp_transcript.read_text(encoding="utf-8")
                final_txt.write_text(content, encoding="utf-8")
                _log(f"    transcript.txt guardado ({len(content)} chars)")
            else:
                _log("    !!! temp_transcript no existe")
        else:
            _log("    Modo solo-audio: transcript.txt omitido")

        metadata = {
            "subject":          self.record_tab.subject_input.text().strip(),
            "context":          self.record_tab.context_input.text().strip(),
            "created_at":       datetime.now().isoformat(),
            "duration_seconds": self._elapsed,
            "model":            WHISPER_MODEL_SIZE if mode in ("both","transcript") else None,
            "language":         "es",
            "recording_mode":   mode,
        }
        with open(self.current_session_path / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        self.status_bar.showMessage(f"Sesión guardada → {self.current_session_path}")
        _log(f">>> _save_session() completado: {self.current_session_path}")

    def _refresh_library(self):
        self.lib_tab.subject_list.clear()
        if BASE_DIR.exists():
            for d in sorted(BASE_DIR.iterdir()):
                if d.is_dir():
                    self.lib_tab.subject_list.addItem(d.name)

    def _load_sessions(self, item):
        self.lib_tab.session_list.clear()
        for d in sorted((BASE_DIR / item.text()).iterdir(), reverse=True):
            if d.is_dir():
                li = QListWidgetItem(d.name)
                li.setData(Qt.ItemDataRole.UserRole, str(d))
                self.lib_tab.session_list.addItem(li)

    def _open_session(self, item):
        folder = Path(item.data(Qt.ItemDataRole.UserRole))

        # Transcripción
        txt = folder / "transcript.txt"
        self.lib_tab.transcript_view.setPlainText(
            txt.read_text(encoding="utf-8") if txt.exists()
            else "(Sin transcripción disponible)")

        # Audio — buscar en orden de preferencia (ogg > flac > wav)
        audio = next((folder / f for f in ("audio.ogg", "audio.flac", "audio.wav")
                      if (folder / f).exists()), None)
        if audio:
            _log(f"    Cargando audio en player: {audio}")
            self.lib_tab.player.load(str(audio))
        else:
            self.lib_tab.player.file_lbl.setText("⚠  Sin audio en esta sesión")
            self.lib_tab.player.play_btn.setEnabled(False)
            self.lib_tab.player.stop_btn.setEnabled(False)

    # ── TRANSCRIBIR ARCHIVO ──────────────────────────────────────────────────

    def _browse_audio_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo de audio",
            str(Path.home()),
            "Audio (*.wav *.mp3 *.ogg *.m4a *.flac *.mp4 *.webm *.aac *.wma);;Todos (*.*)"
        )
        if not path: return
        self._audio_file_path = path
        self.transcribe_tab.file_label.setText(path)
        self.transcribe_tab.transcribe_btn.setEnabled(True)
        self.transcribe_tab.result_area.clear()
        self.transcribe_tab.status_lbl.setText("")
        self.transcribe_tab.copy_btn.setEnabled(False)
        self.transcribe_tab.save_btn.setEnabled(False)
        _log(f"    Archivo seleccionado: {path}")

    def _start_file_transcription(self):
        path = getattr(self, "_audio_file_path", None)
        if not path or not Path(path).exists():
            QMessageBox.warning(self, "Sin archivo", "Selecciona primero un archivo de audio.")
            return

        context = self.transcribe_tab.context_input.text().strip()
        prompt = (
            f"Transcripción de un audio en español"
            f"{' sobre ' + context if context else ''}."
        )

        self._file_result_queue = queue.Queue()
        self._file_worker = FileTranscriptionWorker(path, self._file_result_queue, prompt)
        self._file_worker.start()

        # Activar UI de progreso
        self.transcribe_tab.transcribe_btn.setEnabled(False)
        self.transcribe_tab.browse_btn.setEnabled(False)
        self.transcribe_tab.progress_bar.setVisible(True)
        self.transcribe_tab.status_lbl.setText("⏳ Transcribiendo… esto puede tardar según la duración del archivo")
        self.transcribe_tab.result_area.setPlaceholderText("Procesando…")

        # Poll de resultados cada 400ms
        self._file_poll = QTimer(self)
        self._file_poll.setInterval(400)
        self._file_poll.timeout.connect(self._poll_file_results)
        self._file_poll.start()
        _log("    Transcripción de archivo iniciada")

    def _poll_file_results(self):
        try:
            while True:
                msg_type, payload = self._file_result_queue.get_nowait()
                _log(f"    [FILE_POLL] {msg_type}: {str(payload)[:80]}")

                if msg_type == "partial":
                    self.transcribe_tab.result_area.setPlainText(payload)
                    self.transcribe_tab.result_area.verticalScrollBar().setValue(
                        self.transcribe_tab.result_area.verticalScrollBar().maximum())

                elif msg_type == "done":
                    self._file_poll.stop()
                    self.transcribe_tab.progress_bar.setVisible(False)
                    self.transcribe_tab.transcribe_btn.setEnabled(True)
                    self.transcribe_tab.browse_btn.setEnabled(True)
                    self.transcribe_tab.result_area.setPlainText(payload)
                    words = len(payload.split())
                    self.transcribe_tab.status_lbl.setText(
                        f"✅ Transcripción completada — {words} palabras")
                    self.transcribe_tab.copy_btn.setEnabled(bool(payload))
                    self.transcribe_tab.save_btn.setEnabled(bool(payload))
                    self.status_bar.showMessage("Transcripción de archivo completada.")

                elif msg_type == "error":
                    self._file_poll.stop()
                    self.transcribe_tab.progress_bar.setVisible(False)
                    self.transcribe_tab.transcribe_btn.setEnabled(True)
                    self.transcribe_tab.browse_btn.setEnabled(True)
                    self.transcribe_tab.status_lbl.setText("⚠ Error durante la transcripción")
                    LOG_FILE.write_text(payload, encoding="utf-8")
                    QMessageBox.critical(self, "Error de transcripci\u00f3n",
                        "Ocurri\u00f3 un error al transcribir el archivo.\n"
                        "Posibles causas:\n"
                        "\u2022 Formato no soportado (instala ffmpeg)\n"
                        "\u2022 Archivo da\u00f1ado o vac\u00edo\n\n"
                        "Detalle en error.log")
        except queue.Empty:
            pass

    def _copy_transcription(self):
        text = self.transcribe_tab.result_area.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.transcribe_tab.status_lbl.setText("✅ Copiado al portapapeles")
            _log("    Transcripción copiada al portapapeles")

    def _save_transcription_txt(self):
        text = self.transcribe_tab.result_area.toPlainText()
        if not text: return
        # Sugerir nombre basado en el archivo de audio
        src = getattr(self, "_audio_file_path", "transcripcion")
        default = str(Path(src).with_suffix(".txt"))
        path, _ = QFileDialog.getSaveFileName(
            self, "Guardar transcripción", default,
            "Archivo de texto (*.txt);;Todos (*.*)"
        )
        if not path: return
        Path(path).write_text(text, encoding="utf-8")
        self.transcribe_tab.status_lbl.setText(f"✅ Guardado en {Path(path).name}")
        self.status_bar.showMessage(f"Transcripción guardada: {path}")
        _log(f"    Transcripción guardada en: {path}")

        # ── GESTIÓN DE BIBLIOTECA ────────────────────────────────────────────────

    def _on_subject_selection(self, current, _prev):
        has = current is not None
        self.lib_tab.btn_rename_subj.setEnabled(has)
        self.lib_tab.btn_del_subj.setEnabled(has)

    def _on_session_selection(self, current, _prev):
        has = current is not None
        self.lib_tab.btn_rename_sess.setEnabled(has)
        self.lib_tab.btn_move_sess.setEnabled(has)
        self.lib_tab.btn_del_sess.setEnabled(has)

    def _selected_subject(self):
        item = self.lib_tab.subject_list.currentItem()
        return item.text() if item else None

    def _selected_session_path(self):
        item = self.lib_tab.session_list.currentItem()
        if not item: return None
        return Path(item.data(Qt.ItemDataRole.UserRole))

    # ── Nueva asignatura ─────────────────────────────────────────────────
    def _new_subject(self):
        name, ok = QInputDialog.getText(self, "Nueva Asignatura",
            "Nombre de la asignatura:", text="")
        if not ok or not name.strip(): return
        name = name.strip()
        new_path = BASE_DIR / name
        if new_path.exists():
            QMessageBox.warning(self, "Ya existe",
                f"La asignatura '{name}' ya existe."); return
        new_path.mkdir(parents=True)
        _log(f"    Nueva asignatura creada: {new_path}")
        self._refresh_library()
        # Seleccionar la nueva
        for i in range(self.lib_tab.subject_list.count()):
            if self.lib_tab.subject_list.item(i).text() == name:
                self.lib_tab.subject_list.setCurrentRow(i)
                break

    # ── Renombrar asignatura ─────────────────────────────────────────────
    def _rename_subject(self):
        old_name = self._selected_subject()
        if not old_name: return
        new_name, ok = QInputDialog.getText(self, "Renombrar Asignatura",
            "Nuevo nombre:", text=old_name)
        if not ok or not new_name.strip() or new_name.strip() == old_name: return
        new_name = new_name.strip()
        old_path = BASE_DIR / old_name
        new_path = BASE_DIR / new_name
        if new_path.exists():
            QMessageBox.warning(self, "Ya existe",
                f"Ya existe una asignatura llamada '{new_name}'."); return
        try:
            old_path.rename(new_path)
            _log(f"    Asignatura renombrada: {old_name} → {new_name}")
            self._refresh_library()
            for i in range(self.lib_tab.subject_list.count()):
                if self.lib_tab.subject_list.item(i).text() == new_name:
                    self.lib_tab.subject_list.setCurrentRow(i)
                    self._load_sessions(self.lib_tab.subject_list.item(i))
                    break
        except Exception as e:
            QMessageBox.critical(self, "Error", "No se pudo renombrar:\n" + str(e))

    # ── Eliminar asignatura ──────────────────────────────────────────────
    def _delete_subject(self):
        name = self._selected_subject()
        if not name: return
        path = BASE_DIR / name
        n_sessions = sum(1 for d in path.iterdir() if d.is_dir()) if path.exists() else 0
        msg = ("¿Eliminar la asignatura '" + name + "' y todas sus " + str(n_sessions) + " sesiones?\n\nEsta acción NO se puede deshacer.")
        reply = QMessageBox.question(self, "Eliminar Asignatura", msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if reply != QMessageBox.StandardButton.Yes: return
        try:
            import shutil
            shutil.rmtree(path)
            _log(f"    Asignatura eliminada: {path}")
            self.lib_tab.session_list.clear()
            self.lib_tab.transcript_view.clear()
            self._refresh_library()
        except Exception as e:
            QMessageBox.critical(self, "Error", "No se pudo eliminar:\n" + str(e))

    # ── Renombrar sesión ─────────────────────────────────────────────────
    def _rename_session(self):
        sess_path = self._selected_session_path()
        if not sess_path: return
        old_name = sess_path.name
        new_name, ok = QInputDialog.getText(self, "Renombrar Sesión",
            "Nuevo nombre de la sesión:", text=old_name)
        if not ok or not new_name.strip() or new_name.strip() == old_name: return
        new_name = new_name.strip()
        new_path = sess_path.parent / new_name
        if new_path.exists():
            QMessageBox.warning(self, "Ya existe",
                f"Ya existe una sesión llamada '{new_name}'."); return
        try:
            sess_path.rename(new_path)
            _log(f"    Sesión renombrada: {old_name} → {new_name}")
            subj_item = self.lib_tab.subject_list.currentItem()
            if subj_item:
                self._load_sessions(subj_item)
        except Exception as e:
            QMessageBox.critical(self, "Error", "No se pudo renombrar:\n" + str(e))

    # ── Eliminar sesión ──────────────────────────────────────────────────
    def _delete_session(self):
        sess_path = self._selected_session_path()
        if not sess_path: return
        msg = ("¿Eliminar la sesión '" + sess_path.name + "'?\n\nSe borrarán el audio y la transcripción.\nEsta acción NO se puede deshacer.")
        reply = QMessageBox.question(self, "Eliminar Sesión", msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No)
        if reply != QMessageBox.StandardButton.Yes: return
        try:
            # Destruir y re-crear el QMediaPlayer — única forma fiable de
            # liberar el handle de archivo en Windows (stop+setSource no basta)
            self.lib_tab.player.release_file()
            QApplication.processEvents()

            import shutil, time
            for attempt in range(5):
                try:
                    shutil.rmtree(sess_path)
                    break
                except PermissionError:
                    if attempt == 4: raise
                    time.sleep(0.25)
                    QApplication.processEvents()
            _log(f"    Sesión eliminada: {sess_path}")
            self.lib_tab.transcript_view.clear()
            subj_item = self.lib_tab.subject_list.currentItem()
            if subj_item:
                self._load_sessions(subj_item)
        except Exception as e:
            QMessageBox.critical(self, "Error", "No se pudo eliminar:\n" + str(e))

    # ── Mover sesión a otra asignatura ───────────────────────────────────
    def _move_session(self):
        sess_path = self._selected_session_path()
        if not sess_path: return
        current_subj = sess_path.parent.name

        # Obtener lista de asignaturas disponibles (sin la actual)
        subjects = [d.name for d in sorted(BASE_DIR.iterdir())
                    if d.is_dir() and d.name != current_subj]
        if not subjects:
            QMessageBox.information(self, "Sin destinos", "No hay otras asignaturas a las que mover esta sesión.\nCrea primero una asignatura destino."); return

        dest, ok = QInputDialog.getItem(self, "Mover Sesión",
            f"Mover '{sess_path.name}' a la asignatura:",
            subjects, 0, False)
        if not ok: return

        dest_path = BASE_DIR / dest / sess_path.name
        if dest_path.exists():
            QMessageBox.warning(self, "Ya existe",
                f"Ya existe una sesión con ese nombre en '{dest}'."); return
        try:
            import shutil
            shutil.move(str(sess_path), str(dest_path))
            _log(f"    Sesión movida: {sess_path} → {dest_path}")
            self.lib_tab.transcript_view.clear()
            subj_item = self.lib_tab.subject_list.currentItem()
            if subj_item:
                self._load_sessions(subj_item)
            self._refresh_library()
        except Exception as e:
            QMessageBox.critical(self, "Error", "No se pudo mover:\n" + str(e))

    # ── Menús contextuales ────────────────────────────────────────────────
    def _ctx_subject(self, pos):
        item = self.lib_tab.subject_list.itemAt(pos)
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu{background:#161b22;border:1px solid #30363d;color:#e6edf3;padding:4px;}"
            "QMenu::item{padding:8px 20px;border-radius:4px;}"
            "QMenu::item:selected{background:#1f6feb;}")
        a_new    = menu.addAction("➕  Nueva asignatura")
        menu.addSeparator()
        a_rename = menu.addAction("✏️  Renombrar")
        a_delete = menu.addAction("🗑  Eliminar asignatura")
        a_rename.setEnabled(item is not None)
        a_delete.setEnabled(item is not None)
        action = menu.exec(self.lib_tab.subject_list.mapToGlobal(pos))
        if action == a_new:    self._new_subject()
        elif action == a_rename: self._rename_subject()
        elif action == a_delete: self._delete_subject()

    def _ctx_session(self, pos):
        item = self.lib_tab.session_list.itemAt(pos)
        if not item: return
        self.lib_tab.session_list.setCurrentItem(item)
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu{background:#161b22;border:1px solid #30363d;color:#e6edf3;padding:4px;}"
            "QMenu::item{padding:8px 20px;border-radius:4px;}"
            "QMenu::item:selected{background:#1f6feb;}")
        a_rename = menu.addAction("✏️  Renombrar sesión")
        a_move   = menu.addAction("↪️  Mover a otra asignatura")
        menu.addSeparator()
        a_delete = menu.addAction("🗑  Eliminar sesión")
        action = menu.exec(self.lib_tab.session_list.mapToGlobal(pos))
        if action == a_rename: self._rename_session()
        elif action == a_move:   self._move_session()
        elif action == a_delete: self._delete_session()

    def closeEvent(self, event):
        _log(">>> closeEvent llamado")
        self._clock.stop(); self._poll.stop()
        if self.audio_recorder and self.audio_recorder.isRunning():
            self.audio_recorder.stop(); self.audio_recorder.wait(3000)
        if self.transcriber and self.transcriber.is_alive():
            self.transcriber.stop(); self.transcriber.join(timeout=5)
        _log(">>> App cerrada correctamente")
        event.accept()


# ─────────────────────────────────────────────────────────────────────────────
#  ENTRADA
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    try:
        _log(">>> Creando QApplication...")
        app = QApplication(sys.argv)
        app.setStyleSheet(QSS)
        _log(">>> Creando MainWindow...")
        win = MainWindow()
        win.show()
        _log(">>> App visible — entrando al event loop")
        sys.exit(app.exec())
    except Exception:
        _log("!!! FATAL en __main__:\n" + traceback.format_exc())
        sys.exit(1)
