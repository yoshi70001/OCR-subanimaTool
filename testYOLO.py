import cv2
import numpy as np
import os
import subprocess
import torch
import torchaudio
def seconds_to_hmsms(seconds):
    """Convierte segundos a un string H_M_S_MS."""
    if not isinstance(seconds, (int, float)):
        return "0_0_0_0"
        
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h}_{m}_{s}_{ms}"
# -------------------------------------------------
# 0. Parámetros de configuración
# -------------------------------------------------
VIDEO_PATH   = r"E:\PROCESO\EXTRACTOR DE SUBS2\[Metroteam] Read or Die TV\[Metroteam] Read or Die TV - 01 [199FF35A].avi"
OUTPUT_DIR   = "frames_con_subtitulos"
AUDIO_PATH   = "temp_audio.wav"
SAMPLE_RATE  = 16000          # 16 kHz → el mismo que usas en ffmpeg
YOLO_MODEL   = "model.pt" # → modelo entrenado para detectar texto en anime

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------------------------
# 1. Cargar modelo YOLO (ultralytics)
# -------------------------------------------------
# pip install ultralytics   # si no lo tienes
from ultralytics import YOLO
yolo = YOLO(model=YOLO_MODEL)

# -------------------------------------------------
# 2. Extraer audio del video (mono, 16 kHz) con ffmpeg
# -------------------------------------------------
ffmpeg_cmd = [
    "ffmpeg",
    "-y",                     # sobrescribe sin preguntar
    "-i", VIDEO_PATH,
    "-ac", "1",               # canal mono
    "-ar", str(SAMPLE_RATE),  # 16 kHz
    AUDIO_PATH
]
subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# -------------------------------------------------
# 3. Obtener FPS del video (necesario para mapear tiempo ↔ frame)
# -------------------------------------------------
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"No se pudo abrir el video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30.0   # fallback a 30 fps si falla

# -------------------------------------------------
# 4. Cargar modelo Silero VAD
# -------------------------------------------------
torch.set_num_threads(os.cpu_count() or 14)
vad_model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    force_reload=False
)

# Ensure utils is iterable (handle possible dict return)
if not isinstance(utils, (list, tuple)):
    utils = list(utils.values()) if hasattr(utils, 'values') else [utils]

(get_speech_timestamps,
 _,
 read_audio,
 VADIterator,
 _) = utils

# ------------------------------------------------------------------
# 5. Leer audio y obtener timestamps de voz (en **segundos**)
# ------------------------------------------------------------------
wav = read_audio(AUDIO_PATH, sampling_rate=SAMPLE_RATE)   # Tensor 1‑D (float)
speech_segments = get_speech_timestamps(wav, vad_model, sampling_rate=SAMPLE_RATE)

# Conversión a segundos (start / end están en muestras)
speech_intervals_sec = [
    (seg["start"] / SAMPLE_RATE, seg["end"] / SAMPLE_RATE)
    for seg in speech_segments
]

print("\nSegments (seconds):")
for i, (s, e) in enumerate(speech_intervals_sec, 1):
    print(f"  {i:02d}: {s:.3f}s  →  {e:.3f}s")

# ------------------------------------------------------------------
# 6. Helper: ¿el timestamp actual está dentro de algún segmento de voz?
# ------------------------------------------------------------------
def is_timestamp_in_speech(ts: float, intervals) -> bool:
    """
    Devuelve True si `ts` (en segundos) cae dentro de al menos
    uno de los intervalos de voz.
    """
    for start, end in intervals:
        if start <= ts <= end:
            return True
    return False

# -------------------------------------------------
# 7. Procesar frames del video
# -------------------------------------------------
frame_count = 0
saved_count = 0

# --- Variables para la nueva lógica de guardado ---
last_detection_areas = set()
is_in_detection_sequence = False
sequence_start_time = 0.0
frame_to_save = None
# --- Fin de variables ---

def area_change_exceeds_tolerance(prev_areas: set, cur_areas: set, tolerance: float = 0.20) -> bool:
    """
    Returns True if the change between the previous and current detection
    areas is larger than `tolerance` (default 10 %) of the previous
    representative area.
    """
    if not prev_areas:          # No previous detection → treat as changed
        return True
    if not cur_areas:           # No current detection → changed
        return True

    prev_max = max(prev_areas)
    cur_max = max(cur_areas)

    # Compute relative difference
    diff = abs(cur_max - prev_max) / prev_max
    return diff > tolerance

print("\n=== INICIO DEL PROCESADO ===")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame_count%int(fps/3) != 0:
        # Timestamp del frame actual (segundos)
        timestamp = frame_count / fps

        # Sólo procesamos frames que estén dentro de un segmento de voz
        if not is_timestamp_in_speech(timestamp, speech_intervals_sec):
            frame_count += 1
            continue

        # YOLO espera RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Inferencia YOLO (el método `predict` acepta np.ndarray)
        results = yolo.predict(
            rgb_frame,
            imgsz=640,
            conf=0.4,
            iou=0.45,
            verbose=False               # evita prints innecesarios
        )

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            frame_count += 1
            continue

        text_detected = False

        # Dibujar bounding‑boxes
        for box in boxes:
            # Cada atributo es un tensor de una única fila → *[0]*
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())

            # Asumimos que la clase 0 corresponde a “texto”
            if cls == 0:
                text_detected = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"Text: {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # --- Nueva lógica de guardado por secuencias ---
        current_detection_areas = set()
        if text_detected:
            for box in boxes:
                if int(box.cls[0].item()) == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    # Usamos un área redondeada para evitar pequeñas fluctuaciones
                    area = round(((x2 - x1) * (y2 - y1)) / 100) * 100
                    current_detection_areas.add(area)

        # Comprobar si la detección ha cambiado o ha terminado
        detection_has_changed = current_detection_areas != last_detection_areas

        if is_in_detection_sequence and detection_has_changed:
            # La secuencia anterior ha terminado, la guardamos
            end_time = (frame_count - 1) / fps
            if frame_to_save is not None:
                out_path = os.path.join(
                    OUTPUT_DIR,
                    f"frame_{seconds_to_hmsms(sequence_start_time)}_{seconds_to_hmsms(end_time)}.jpg"
                )
                cv2.imwrite(out_path, frame_to_save)
                saved_count += 1
            is_in_detection_sequence = False
            frame_to_save = None

        # Iniciar una nueva secuencia si hay detecciones ahora
        if not is_in_detection_sequence and text_detected:
            is_in_detection_sequence = True
            sequence_start_time = timestamp
            frame_to_save = frame.copy() # Guardamos una copia del primer frame

        # Actualizar el estado para el siguiente ciclo
        last_detection_areas = current_detection_areas
        # --- Fin de la nueva lógica ---

    frame_count += 1

        # Progreso cada 100 frames
    if frame_count % 100 == 0:
        print(f"→ {frame_count} frames procesados | {saved_count} guardados")

# -------------------------------------------------
# 8. Cierre y limpieza
# -------------------------------------------------
# Guardar la última secuencia si el video termina durante una
if is_in_detection_sequence and frame_to_save is not None:
    end_time = (frame_count - 1) / fps
    out_path = os.path.join(
        OUTPUT_DIR,
        f"frame_{seconds_to_hmsms(sequence_start_time)}_{seconds_to_hmsms(end_time)}.jpg"
    )
    cv2.imwrite(out_path, frame_to_save)
    saved_count += 1

cap.release()
print("\n=== PROCESADO FINALIZADO ===")
print(f"Frames totales leídos : {frame_count}")
print(f"Frames con texto guardados : {saved_count}")

# (Opcional) borrar audio temporal
try:
    os.remove(AUDIO_PATH)
except OSError:
    pass
