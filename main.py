import os
import time
import multiprocessing
import torch
from pathlib import Path
from ultralytics import YOLO
from dotenv import load_dotenv

import config
from file_handler import get_video_files
from ocr_services import run_gemini_ocr, run_ollama_ocr, run_ocr_on_video_folder,run_lightonocr_ocr
from processing_core import process_single_video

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

    # Configuración para el procesamiento por lotes (desde config.py)
    batch_process_config = {
        'disable_vad': config.DISABLE_VAD,
        'vad_engine': config.VAD_ENGINE,
        'region_option': config.REGION_OPTION
    }

    for i, video_file in enumerate(video_files, 1):
        print(f"\n" + "="*60)
        print(f"PROCESANDO VIDEO {i}/{len(video_files)}")
        print("="*60)

        try:
            saved_count, video_time, rgb_output_dir = process_single_video(video_file, yolo, batch_process_config)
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
                elif config.OCR_ENGINE == 'LightOnOCR':
                    run_lightonocr_ocr(rgb_output_dir, video_name)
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
