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
VIDEO_PATH   = r"D:\DataSet\videos\Jushin Liger - 01 Sub Ita [x7d9dpt].mp4"
OUTPUT_DIR   = "frames_con_subtitulos"
AUDIO_PATH   = "temp_audio.wav"
SAMPLE_RATE  = 16000          # 16 kHz → el mismo que usas en ffmpeg
YOLO_MODEL   = "model.pt"     # → modelo entrenado para detectar texto en anime

# --- MEJORA 1: Parámetro para controlar los FPS a procesar ---
# Procesa N fotogramas por segundo. Un valor entre 3 y 5 es suficiente
# para detectar subtítulos sin procesar el video completo.
PROCESSING_FPS = 5

# Parámetro para desactivar VAD (Voice Activity Detection)
DISABLE_VAD = True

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
print("Extrayendo audio del video...")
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

video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0   # fallback a 30 fps si falla

# -------------------------------------------------
# 4. Cargar modelo Silero VAD
# -------------------------------------------------
print("Cargando modelo de Detección de Actividad de Voz (VAD)...")
torch.set_num_threads(os.cpu_count() or 1)
vad_model, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    force_reload=False
)

(get_speech_timestamps, _, read_audio, VADIterator, _) = utils

# ------------------------------------------------------------------
# 5. Leer audio y obtener timestamps de voz (en **segundos**)
# ------------------------------------------------------------------
print("Detectando segmentos de voz en el audio...")
wav = read_audio(AUDIO_PATH, sampling_rate=SAMPLE_RATE)   # Tensor 1‑D (float)
speech_segments = get_speech_timestamps(wav, vad_model, sampling_rate=SAMPLE_RATE)

# Conversión a segundos (start / end están en muestras)
speech_intervals_sec = [
    (seg["start"] / SAMPLE_RATE, seg["end"] / SAMPLE_RATE)
    for seg in speech_segments
]

print(f"Se encontraron {len(speech_intervals_sec)} segmentos de voz.")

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

# --- MEJORA 2: Función de comparación de subtítulos más robusta ---
def subtitle_sequence_has_changed(prev_areas: set, cur_areas: set, tolerance: float = 0.15) -> bool:
    """
    Determina si una secuencia de subtítulos ha cambiado significativamente.
    Un cambio se define como:
    1. El número de recuadros de texto (subtítulos) es diferente.
    2. El área total de los recuadros ha cambiado por encima de una tolerancia.
    """
    # Si el número de cajas de texto cambia, es un cambio definitivo.
    if len(prev_areas) != len(cur_areas):
        return True

    # Si ambos están vacíos, no hay cambio.
    if not prev_areas:
        return False

    # Si el número de cajas es el mismo, comparamos el área total
    # para ser robustos a pequeñas variaciones de detección.
    prev_total_area = sum(prev_areas)
    cur_total_area = sum(cur_areas)

    # Evitar división por cero si el área anterior era 0.
    if prev_total_area == 0:
        return cur_total_area > 0

    diff = abs(cur_total_area - prev_total_area) / prev_total_area
    return diff > tolerance

# -------------------------------------------------
# 7. Procesar frames del video
# -------------------------------------------------
frame_count = 0
saved_count = 0

last_detection_areas = set()
is_in_detection_sequence = False
sequence_start_time = 0.0
frame_to_save = None

# Intervalo para saltar fotogramas y acelerar el proceso
frame_skip_interval = max(1, int(video_fps // PROCESSING_FPS))

print(f"\n=== INICIO DEL PROCESADO (a {PROCESSING_FPS} FPS, 1 de cada {frame_skip_interval} frames) ===")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- LÓGICA DE MUESTREO DE FRAMES (MEJORA 1) ---
    # Si no es el turno de este fotograma, lo saltamos.
    if frame_count % frame_skip_interval != 0:
        frame_count += 1
        continue
    
    timestamp = frame_count / video_fps

    # Sólo procesamos frames que estén dentro de un segmento de voz, a menos que VAD esté desactivado
    if not DISABLE_VAD and not is_timestamp_in_speech(timestamp, speech_intervals_sec):
        frame_count += 1
        continue

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = yolo.predict(rgb_frame, imgsz=640, conf=0.25, iou=0.45, verbose=False)

    boxes = results[0].boxes or []
    text_detected = boxes is not None and len(boxes) > 0 and any(int(b.cls[0].item()) == 0 for b in boxes)
    
    current_detection_areas = set()
    if text_detected:
        for box in boxes:
            if int(box.cls[0].item()) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                area = (x2 - x1) * (y2 - y1)
                current_detection_areas.add(area)

    # --- LÓGICA DE GUARDADO MEJORADA (MEJORA 2) ---
    # Comprobar si la secuencia de subtítulos ha cambiado significativamente.
    detection_has_changed = subtitle_sequence_has_changed(last_detection_areas, current_detection_areas)

    if is_in_detection_sequence and detection_has_changed:
        # La secuencia anterior ha terminado, la guardamos.
        end_time = (frame_count - 1) / video_fps
        if frame_to_save is not None:
            out_path = os.path.join(
                OUTPUT_DIR,
                f"frame_{seconds_to_hmsms(sequence_start_time)}_{seconds_to_hmsms(end_time)}.jpg"
            )
            cv2.imwrite(out_path, frame_to_save)
            saved_count += 1
        is_in_detection_sequence = False
        frame_to_save = None

    # Iniciar una nueva secuencia si hay detecciones y no estábamos en una.
    if not is_in_detection_sequence and text_detected:
        is_in_detection_sequence = True
        sequence_start_time = timestamp
        
        # Opcional: Dibujar bounding-boxes solo en la imagen guardada
        frame_with_boxes = frame.copy()
        for box in boxes:
            if int(box.cls[0].item()) == 0:
                 x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                 cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
        frame_to_save = frame_with_boxes

    # Actualizar el estado para el siguiente ciclo.
    last_detection_areas = current_detection_areas
    
    frame_count += 1

    # Progreso cada 100 frames procesados (no leídos)
    if (frame_count // frame_skip_interval) % 100 == 0:
        print(f"→ {frame_count} frames leídos | {saved_count} imágenes guardadas")

# -------------------------------------------------
# 8. Cierre y limpieza
# -------------------------------------------------
# Guardar la última secuencia si el video termina durante una.
if is_in_detection_sequence and frame_to_save is not None:
    end_time = (frame_count - 1) / video_fps
    out_path = os.path.join(
        OUTPUT_DIR,
        f"frame_{seconds_to_hmsms(sequence_start_time)}_{seconds_to_hmsms(end_time)}.jpg"
    )
    cv2.imwrite(out_path, frame_to_save)
    saved_count += 1

cap.release()
print("\n=== PROCESADO FINALIZADO ===")
print(f"Frames totales leídos    : {frame_count}")
print(f"Frames con texto guardados : {saved_count}")

# (Opcional) borrar audio temporal
try:
    os.remove(AUDIO_PATH)
    print("Audio temporal eliminado.")
except OSError as e:
    print(f"No se pudo eliminar el audio temporal: {e}")
