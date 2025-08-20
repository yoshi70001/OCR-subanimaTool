import cv2
import numpy as np
import os
import subprocess
import torch
import torchaudio
import time
import multiprocessing
import bisect
from ultralytics import YOLO

# -------------------------------------------------
# 0. Parámetros de configuración
# -------------------------------------------------
VIDEO_PATH   = r"E:\TORRENTS\[Ancient Legend Fansubs] Jikuu Tantei Genshi-kun\[Ancient Legend Fansubs] Jikuu Tantei Genshi-kun 014 - The Visiting Lady is T.P. Lady [C308CF7E].avi"
OUTPUT_DIR   = "RGBImages"
AUDIO_PATH   = "temp_audio.wav"
SAMPLE_RATE  = 16000
YOLO_MODEL   = "model_nano.pt"
PROCESSING_FPS = 5
BATCH_SIZE = 16
DISABLE_VAD = True

def seconds_to_hmsms(seconds):
    """Convierte segundos a un string HH_MM_SS_MSS."""
    if not isinstance(seconds, (int, float)):
        return "00_00_00_000"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}_{m:02d}_{s:02d}_{ms:03d}"

def extract_audio_task(video_path, audio_path, sample_rate):
    """Función para ejecutar ffmpeg en un proceso separado."""
    print("Iniciando extracción de audio en segundo plano...")
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-ac", "1", "-ar", str(sample_rate), audio_path
    ]
    subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("Extracción de audio finalizada.")

def is_timestamp_in_speech_optimized(ts: float, starts: np.ndarray, ends: np.ndarray) -> bool:
    """Usa búsqueda binaria para verificar si el timestamp está en un intervalo de voz."""
    idx = bisect.bisect_right(starts, ts) - 1
    if idx >= 0 and ts <= ends[idx]:
        return True
    return False

def subtitle_sequence_has_changed(prev_areas: set, cur_areas: set, tolerance: float = 0.15) -> bool:
    """Determina si una secuencia de subtítulos ha cambiado significativamente."""
    if len(prev_areas) != len(cur_areas):
        return True
    if not prev_areas:
        return False
    prev_total_area = sum(prev_areas)
    cur_total_area = sum(cur_areas)
    if prev_total_area == 0:
        return cur_total_area > 0
    diff = abs(cur_total_area - prev_total_area) / prev_total_area
    return diff > tolerance

def process_batch(yolo, frames, metadata, saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time, video_fps):
    """
    Procesa un lote de frames con YOLO y aplica la lógica de guardado.
    """
    if not frames:
        return saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time

    results_batch = yolo.predict(frames, imgsz=640, conf=0.25, iou=0.45, verbose=False)

    for i, results in enumerate(results_batch):
        meta = metadata[i]
        timestamp = meta["timestamp"]
        original_frame = meta["original_frame"]

        boxes = results.boxes or []
        text_detected = any(int(b.cls[0].item()) == 0 for b in boxes)
        
        current_detection_areas = set()
        if text_detected:
            for box in boxes:
                if int(box.cls[0].item()) == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    area = (x2 - x1) * (y2 - y1)
                    current_detection_areas.add(area)

        detection_has_changed = subtitle_sequence_has_changed(last_detection_areas, current_detection_areas)

        if is_in_detection_sequence and detection_has_changed:
            end_time = timestamp - (1 / video_fps) # El final fue el frame *anterior*
            if frame_to_save is not None:
                out_path = os.path.join(
                    OUTPUT_DIR,
                    f"{seconds_to_hmsms(sequence_start_time)}__{seconds_to_hmsms(end_time)}.jpg"
                )
                cv2.imwrite(out_path, frame_to_save)
                saved_count += 1
            is_in_detection_sequence = False
            frame_to_save = None

        if not is_in_detection_sequence and text_detected:
            is_in_detection_sequence = True
            sequence_start_time = timestamp
            
            frame_with_boxes = original_frame.copy()
            # for box in boxes:
            #     if int(box.cls[0].item()) == 0:
            #          x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            #          cv2.rectangle(frame_with_boxes, (x1, y1), (x2, y2), (0, 255, 0), 2)
            frame_to_save = frame_with_boxes

        last_detection_areas = current_detection_areas
    
    return saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time

def main():
    """Función principal que orquesta todo el proceso."""
   

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    start_time = time.time()
    
    audio_process = multiprocessing.Process(
        target=extract_audio_task,
        args=(VIDEO_PATH, AUDIO_PATH, SAMPLE_RATE)
    )
    audio_process.start()

    print("Cargando modelo YOLO...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # device = 'cpu'
    print(f"Usando dispositivo: {device.upper()}")
    yolo = YOLO(model=YOLO_MODEL)
    yolo.to(device)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {VIDEO_PATH}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    
    speech_starts, speech_ends = np.array([]), np.array([])
    if not DISABLE_VAD:
        print("Cargando modelo de Detección de Actividad de Voz (VAD)...")
        torch.set_num_threads(os.cpu_count() or 1)
        vad_model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False
        )
        (get_speech_timestamps, _, read_audio, _, _) = utils
        audio_process.join()
        
        print("Detectando segmentos de voz en el audio...")
        wav = read_audio(AUDIO_PATH, sampling_rate=SAMPLE_RATE)
        speech_segments = get_speech_timestamps(wav, vad_model, sampling_rate=SAMPLE_RATE)
        
        if speech_segments:
            speech_intervals_sec = sorted(
                [(seg["start"] / SAMPLE_RATE, seg["end"] / SAMPLE_RATE) for seg in speech_segments],
                key=lambda x: x[0]
            )
            speech_starts = np.array([s[0] for s in speech_intervals_sec])
            speech_ends = np.array([s[1] for s in speech_intervals_sec])
            print(f"Se encontraron {len(speech_intervals_sec)} segmentos de voz.")
    else:
        print("Detección de Actividad de Voz (VAD) desactivada.")

    frame_count = 0
    saved_count = 0
    last_detection_areas = set()
    is_in_detection_sequence = False
    sequence_start_time = 0.0
    frame_to_save = None
    
    frames_to_process = []
    frame_metadata = []

    frame_skip_interval = max(1, int(video_fps // PROCESSING_FPS))
    print(f"\n=== INICIO DEL PROCESADO (a {PROCESSING_FPS} FPS, lotes de {BATCH_SIZE}) ===")

    while True:
        ret, frame = cap.read()
        if not ret:
            # CORRECCIÓN: Procesar el último lote que queda antes de salir
            if frames_to_process:
                saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time = process_batch(
                    yolo, frames_to_process, frame_metadata,
                    saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time,
                    video_fps
                )
            break

        current_timestamp = frame_count / video_fps

        if frame_count % frame_skip_interval == 0:
            if DISABLE_VAD or is_timestamp_in_speech_optimized(current_timestamp, speech_starts, speech_ends):
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                # rgb_frame = cv2.bilateralFilter(rgb_frame, 9, 75, 75)
                frames_to_process.append(rgb_frame)
                frame_metadata.append({
                    "timestamp": current_timestamp,
                    "original_frame": frame
                })

        if len(frames_to_process) >= BATCH_SIZE:
            saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time = process_batch(
                yolo, frames_to_process, frame_metadata,
                saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time,
                video_fps
            )
            frames_to_process, frame_metadata = [], []
            
        frame_count += 1
        
        if (frame_count // frame_skip_interval) % 100 == 0 and frame_count > 0:
            processed_frames_approx = (frame_count // frame_skip_interval)
            if processed_frames_approx > 0 and processed_frames_approx % 100 == 0:
                 print(f"→ {frame_count} frames leídos | {saved_count} imágenes guardadas")


    if is_in_detection_sequence and frame_to_save is not None:
        end_time = (frame_count - 1) / video_fps
        out_path = os.path.join(
            OUTPUT_DIR,
            f"{seconds_to_hmsms(sequence_start_time)}__{seconds_to_hmsms(end_time)}.jpg"
        )
        cv2.imwrite(out_path, frame_to_save)
        saved_count += 1

    cap.release()
    total_time = time.time() - start_time
    print("\n=== PROCESADO FINALIZADO ===")
    print(f"Tiempo total de ejecución: {total_time:.2f} segundos")
    print(f"Frames totales leídos    : {frame_count}")
    print(f"Frames con texto guardados : {saved_count}")

    try:
        if not audio_process.is_alive():
            os.remove(AUDIO_PATH)
            print("Audio temporal eliminado.")
    except OSError as e:
        print(f"No se pudo eliminar el audio temporal: {e}")

if __name__ == '__main__':
    # Necesario para que multiprocessing funcione correctamente en Windows
    multiprocessing.freeze_support()
    main()
