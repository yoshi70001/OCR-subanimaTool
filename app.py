import gradio as gr
import torch
from ultralytics import YOLO
from dotenv import load_dotenv
import os
from pathlib import Path

import config
from processing_core import process_single_video
from ocr_services import run_gemini_ocr, run_ollama_ocr, run_ocr_on_video_folder
from file_handler import convert_json_to_srt
from utils import hms_to_seconds

# Cargar modelos y configuraciones globales
load_dotenv()
print("Cargando modelo YOLO...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
yolo = YOLO(model=config.YOLO_MODEL)
yolo.to(device)
print(f"Modelo YOLO cargado en {device.upper()}")

def process_video_interface(video_path, start_time_str, end_time_str, vad_engine, ocr_engine, region_option, progress=gr.Progress()):
    if video_path is None:
        return "Por favor, sube un video.", "No se ha procesado nada."

    progress(0, desc="Iniciando proceso...")
    
    start_sec = hms_to_seconds(start_time_str)
    end_sec = hms_to_seconds(end_time_str)

    process_config = {
        'disable_vad': False,
        'vad_engine': vad_engine,
        'region_option': region_option,
        'start_time': start_sec,
        'end_time': end_sec
    }

    # Simulación de logs
    logs = "Iniciando...\n"
    progress(0.1, desc="Procesando video...")
    
    saved_count, _, rgb_output_dir = process_single_video(video_path, yolo, process_config)
    
    logs += f"Procesamiento de video completado. Se guardaron {saved_count} imágenes.\n"
    progress(0.6, desc="Ejecutando OCR...")

    video_name = Path(video_path).stem
    if saved_count > 0:
        if ocr_engine == 'gemini':
            run_gemini_ocr(rgb_output_dir, video_name)
        elif ocr_engine == 'ollama':
            run_ollama_ocr(rgb_output_dir, video_name)
        elif ocr_engine == 'google_docs':
            video_folder_path = os.path.join(config.OUTPUT_BASE_DIR, video_name)
            run_ocr_on_video_folder(video_folder_path)
        
        logs += f"OCR con {ocr_engine} completado.\n"
        progress(0.9, desc="Generando SRT...")

        # Leer el archivo SRT generado para mostrarlo
        srt_path = os.path.join(config.OUTPUT_BASE_DIR, f"{video_name}.srt")
        srt_content = "No se pudo encontrar el archivo SRT."
        try:
            with open(srt_path, 'r', encoding='utf-8') as f:
                srt_content = f.read()
            logs += "Archivo SRT generado exitosamente."
        except FileNotFoundError:
            logs += f"Error: No se encontró el archivo SRT en {srt_path}"
    else:
        srt_content = "No se generaron imágenes, por lo tanto no hay subtítulos."
        logs += "No se detectó texto en el video."

    progress(1, desc="Completado.")
    return logs, srt_content

with gr.Blocks() as demo:
    gr.Markdown("# Interfaz de Procesamiento de Video para Subtítulos")
    
    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(label="Sube tu video")
            start_time = gr.Textbox(label="Tiempo de Inicio (HH:MM:SS)", value="00:00:00")
            end_time = gr.Textbox(label="Tiempo de Fin (HH:MM:SS)", value="00:00:00")
            
            vad_selector = gr.Dropdown(
                label="Motor de Detección de Voz (VAD)",
                choices=['silero', 'ten_vad'],
                value=config.VAD_ENGINE
            )
            ocr_selector = gr.Dropdown(
                label="Motor de OCR",
                choices=['gemini', 'ollama', 'google_docs'],
                value=config.OCR_ENGINE
            )
            region_selector = gr.Dropdown(
                label="Región de Interés",
                choices=['top', 'bottom', 'both', 'full'],
                value=config.REGION_OPTION
            )
            
            process_button = gr.Button("Procesar Video", variant="primary")

        with gr.Column(scale=2):
            log_output = gr.Textbox(label="Logs del Proceso", lines=15, interactive=False)
            srt_output = gr.Textbox(label="Resultado (SRT)", lines=15, interactive=False)

    process_button.click(
        fn=process_video_interface,
        inputs=[video_input, start_time, end_time, vad_selector, ocr_selector, region_selector],
        outputs=[log_output, srt_output]
    )

if __name__ == "__main__":
    demo.launch()
