import os
import time
import multiprocessing
import torch
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from dotenv import load_dotenv

import config
from file_handler import get_video_files
from audio_processing import (
    extract_audio_task, 
    get_speech_timestamps_silero, 
    get_speech_timestamps_tenvad, 
    is_timestamp_in_speech_optimized
)
from video_processing import apply_region_mask, process_batch
from ocr_services import run_gemini_ocr, run_ollama_ocr, run_ocr_on_video_folder

def process_single_video(video_path, yolo):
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

    speech_starts, speech_ends = np.array([]), np.array([])
    if not config.DISABLE_VAD:
        if config.VAD_ENGINE == 'silero':
            audio_process = multiprocessing.Process(target=extract_audio_task, args=(video_path,))
            audio_process.start()
            audio_process.join()
            speech_starts, speech_ends = get_speech_timestamps_silero()
        elif config.VAD_ENGINE == 'ten_vad':
            speech_starts, speech_ends = get_speech_timestamps_tenvad(video_path)
        else:
            print(f"ADVERTENCIA: Motor VAD '{config.VAD_ENGINE}' no reconocido. Desactivando VAD.")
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

    frame_skip_interval = max(1, int(video_fps // config.PROCESSING_FPS))
    print(f"\n=== INICIO DEL PROCESADO (a {config.PROCESSING_FPS} FPS, lotes de {config.BATCH_SIZE}) ===")

    while True:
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
            if config.DISABLE_VAD or is_timestamp_in_speech_optimized(current_timestamp, speech_starts, speech_ends):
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
        # ... (la lógica de guardado del último frame ya está en process_batch, pero por si acaso)
        # ... esta parte podría necesitar un pequeño refactor en video_processing.py para no duplicar
        from video_processing import REGION_OPTION # Importación local para evitar circularidad
        from utils import seconds_to_hmsms
        h, w = frame_to_save.shape[:2]
        if REGION_OPTION == 'top':
            cropped = frame_to_save[0:h//3, :]
        elif REGION_OPTION == 'bottom':
            cropped = frame_to_save[2*h//3:, :]
        elif REGION_OPTION == 'both':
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

    # Eliminar audio temporal solo si se usó Silero
    if not config.DISABLE_VAD and config.VAD_ENGINE == 'silero':
        try:
            os.remove(config.AUDIO_PATH)
            print("Audio temporal eliminado.")
        except OSError as e:
            print(f"No se pudo eliminar el audio temporal: {e}")

    return saved_count, total_time, rgb_output_dir

def main():
    """Función principal que orquesta el procesamiento de múltiples videos."""
    load_dotenv()
    print("=== SISTEMA DE PROCESAMIENTO BATCH DE VIDEOS ===")
    print(f"Carpeta de videos: {config.VIDEO_FOLDER}")
    print(f"Carpeta base de salida: {config.OUTPUT_BASE_DIR}")

    os.makedirs(config.VIDEO_FOLDER, exist_ok=True)
    os.makedirs(config.OUTPUT_BASE_DIR, exist_ok=True)

    video_files = get_video_files(config.VIDEO_FOLDER)
    if not video_files:
        print(f"No se encontraron archivos de video en {config.VIDEO_FOLDER}")
        print(f"Formatos soportados: {', '.join(config.VIDEO_EXTENSIONS)}")
        return

    print(f"Se encontraron {len(video_files)} archivos de video:")
    for i, video_file in enumerate(video_files, 1):
        print(f"  {i}. {os.path.basename(video_file)}")

    print("\nCargando modelo YOLO...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Usando dispositivo: {device.upper()}")
    yolo = YOLO(model=config.YOLO_MODEL)
    yolo.to(device)

    total_videos_processed = 0
    total_images_saved = 0
    total_time = 0

    for i, video_file in enumerate(video_files, 1):
        print(f"\n" + "="*60)
        print(f"PROCESANDO VIDEO {i}/{len(video_files)}")
        print("="*60)

        try:
            saved_count, video_time, rgb_output_dir = process_single_video(video_file, yolo)
            video_name = Path(video_file).stem

            if saved_count > 0:
                total_videos_processed += 1
                total_images_saved += saved_count
                total_time += video_time

                video_folder_path = os.path.join(config.OUTPUT_BASE_DIR, video_name)

                if config.OCR_ENGINE == 'gemini':
                    run_gemini_ocr(rgb_output_dir, video_name)
                elif config.OCR_ENGINE == 'ollama':
                    run_ollama_ocr(rgb_output_dir, video_name)
                elif config.OCR_ENGINE == 'google_docs':
                    run_ocr_on_video_folder(video_folder_path)
                else:
                    print(f"ADVERTENCIA: Motor de OCR '{config.OCR_ENGINE}' no reconocido. Saltando paso de OCR.")
            else:
                print(f"Video {video_name} no generó imágenes (posiblemente no tiene texto detectable)")

        except Exception as e:
            video_name = Path(video_file).stem
            print(f"ERROR procesando {video_name}: {e}")
            continue

    print("\n" + "="*60)
    print("RESUMEN FINAL DEL PROCESAMIENTO BATCH")
    print("="*60)
    print(f"Videos procesados: {total_videos_processed}/{len(video_files)}")
    print(f"Imágenes totales guardadas: {total_images_saved}")
    print(f"Tiempo total de procesamiento: {total_time:.2f} segundos")

    if total_videos_processed > 0:
        avg_time_per_video = total_time / total_videos_processed
        avg_images_per_video = total_images_saved / total_videos_processed
        print(f"Tiempo promedio por video: {avg_time_per_video:.2f} segundos")
        print(f"Imágenes promedio por video: {avg_images_per_video:.1f}")

    print("¡Procesamiento batch completado!")

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
