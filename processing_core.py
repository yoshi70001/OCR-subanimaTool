import os
import time
import multiprocessing
import torch
import cv2
import numpy as np
from pathlib import Path

import config
from audio_processing import (
    extract_audio_task, 
    get_speech_timestamps_silero, 
    get_speech_timestamps_tenvad, 
    is_timestamp_in_speech_optimized
)
from video_processing import apply_region_mask, process_batch
from utils import seconds_to_hmsms, hms_to_seconds

def process_single_video(video_path, yolo, process_config):
    """Procesa un solo video y guarda los resultados en su carpeta correspondiente."""
    video_name = Path(video_path).stem
    video_output_dir = os.path.join(config.OUTPUT_BASE_DIR, video_name)
    rgb_output_dir = os.path.join(video_output_dir, "RGBImages")

    os.makedirs(rgb_output_dir, exist_ok=True)

    print(f"\n=== PROCESANDO VIDEO: {video_name} ===")
    print(f"Ruta: {video_path}")
    print(f"Carpeta de salida: {video_output_dir}")

    start_time = time.time()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: No se pudo abrir el video: {video_path}")
        return 0, 0.0, ""

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"FPS del video: {video_fps}")
    print(f"Frames totales: {total_frames}")

    start_frame = int(process_config.get('start_time', 0) * video_fps)
    end_frame = int(process_config.get('end_time', total_frames / video_fps) * video_fps)
    if end_frame <= start_frame:
        end_frame = total_frames
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_count = start_frame

    print(f"Procesando desde el segundo {process_config.get('start_time', 0)} (frame {start_frame}) hasta el segundo {process_config.get('end_time', 'final')} (frame {end_frame}).")

    speech_starts, speech_ends = np.array([]), np.array([])
    if not process_config['disable_vad']:
        if process_config['vad_engine'] == 'silero':
            audio_process = multiprocessing.Process(target=extract_audio_task, args=(video_path,))
            audio_process.start()
            audio_process.join()
            speech_starts, speech_ends = get_speech_timestamps_silero()
        elif process_config['vad_engine'] == 'ten_vad':
            speech_starts, speech_ends = get_speech_timestamps_tenvad(video_path)
        else:
            print(f"ADVERTENCIA: Motor VAD '{process_config['vad_engine']}' no reconocido. Desactivando VAD.")
    else:
        print("Detección de Actividad de Voz (VAD) desactivada.")

    saved_count = 0
    last_detection_areas = set()
    is_in_detection_sequence = False
    sequence_start_time = 0.0
    frame_to_save = None

    frames_to_process = []
    frame_metadata = []

    frame_skip_interval = max(1, int(video_fps // config.PROCESSING_FPS))
    print(f"\n=== INICIO DEL PROCESADO (a {config.PROCESSING_FPS} FPS, lotes de {config.BATCH_SIZE}) ===")

    while frame_count < end_frame:
        ret, frame = cap.read()
        if not ret:
            if frames_to_process:
                saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time = process_batch(
                    yolo, frames_to_process, frame_metadata,
                    saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time,
                    video_fps, rgb_output_dir
                )
            break

        current_timestamp = frame_count / video_fps

        if frame_count % frame_skip_interval == 0:
            if process_config['disable_vad'] or is_timestamp_in_speech_optimized(current_timestamp, speech_starts, speech_ends):
                masked_frame = apply_region_mask(frame)
                rgb_frame = cv2.cvtColor(masked_frame, cv2.COLOR_BGR2RGB)
                frames_to_process.append(rgb_frame)
                frame_metadata.append({
                    "timestamp": current_timestamp,
                    "original_frame": frame
                })

        if len(frames_to_process) >= config.BATCH_SIZE:
            saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time = process_batch(
                yolo, frames_to_process, frame_metadata,
                saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time,
                video_fps, rgb_output_dir
            )
            frames_to_process, frame_metadata = [], []

        frame_count += 1

        if int(frame_count // frame_skip_interval) % 100 == 0 and frame_count > 0:
            processed_frames_approx = int(frame_count // frame_skip_interval)
            if processed_frames_approx > 0 and processed_frames_approx % 100 == 0:
                 print(f"→ {frame_count} frames leídos | {saved_count} imágenes guardadas")

    if is_in_detection_sequence and frame_to_save is not None:
        end_time = (frame_count - 1) / video_fps
        h, w = frame_to_save.shape[:2]
        if process_config['region_option'] == 'top':
            cropped = frame_to_save[0:h//3, :]
        elif process_config['region_option'] == 'bottom':
            cropped = frame_to_save[2*h//3:, :]
        elif process_config['region_option'] == 'both':
            top = frame_to_save[0:h//3, :]
            bottom = frame_to_save[2*h//3:, :]
            cropped = np.concatenate((top, bottom), axis=0)
        else:
            cropped = frame_to_save
        out_path = os.path.join(
            rgb_output_dir,
            f"{seconds_to_hmsms(sequence_start_time)}__{seconds_to_hmsms(end_time)}.jpg"
        )
        cv2.imwrite(out_path, cropped)
        saved_count += 1

    cap.release()
    total_time = time.time() - start_time

    print(f"\n=== PROCESADO FINALIZADO PARA {video_name} ===")
    print(f"Tiempo total de ejecución: {total_time:.2f} segundos")
    print(f"Frames totales leídos    : {frame_count}")
    print(f"Frames con texto guardados : {saved_count}")

    if not process_config['disable_vad'] and process_config['vad_engine'] == 'silero':
        try:
            os.remove(config.AUDIO_PATH)
            print("Audio temporal eliminado.")
        except OSError as e:
            print(f"No se pudo eliminar el audio temporal: {e}")

    return saved_count, total_time, rgb_output_dir
