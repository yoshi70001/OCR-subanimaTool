from shutil import copyfile
import cv2
import numpy as np
import os
import subprocess
import torch
import time
import multiprocessing
from ultralytics import YOLO
import glob
from pathlib import Path
import json
from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv
import requests
import base64

# -------------------------------------------------
# 0. Parámetros de configuración
# -------------------------------------------------
VIDEO_FOLDER = r"./videos"  # Carpeta que contiene los videos a procesar
OUTPUT_BASE_DIR = "./videoProcesados"  # Carpeta base para todos los resultados
AUDIO_PATH   = "temp_audio.wav"
SAMPLE_RATE  = 16000
YOLO_MODEL   = "model_nano.pt"
PROCESSING_FPS = 5
BATCH_SIZE = 16
DISABLE_VAD = True

# Region option: 'top', 'bottom', 'both', 'full'
# Selecciona la zona de la imagen que se guardará:
#   'top'    -> solo el tercio superior
#   'bottom' -> solo el tercio inferior
#   'both'   -> combina el tercio superior e inferior (vertical)
#   'full'   -> guarda la imagen completa (valor por defecto)
REGION_OPTION = 'bottom'

# Selector de motor de OCR: 'gemini', 'google_docs' u 'ollama'
OCR_ENGINE = 'ollama'

# Formatos de video soportados
VIDEO_EXTENSIONS = ['.avi', '.mp4', '.mkv', '.mov', '.wmv', '.flv', '.webm', '.m4v']

def seconds_to_hmsms(seconds):
    """Convierte segundos a un string HH_MM_SS_MSS."""
    if not isinstance(seconds, (int, float)):
        return "00_00_00_000"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}_{m:02d}_{s:02d}_{ms:03d}"

def apply_region_mask(frame):
    """Aplica una máscara a la imagen para solo mostrar la región seleccionada, el resto en negro."""
    h, w = frame.shape[:2]
    masked_frame = np.zeros_like(frame)
    
    if REGION_OPTION == 'top':
        masked_frame[0:h//3, :] = frame[0:h//3, :]
    elif REGION_OPTION == 'bottom':
        masked_frame[2*h//3:, :] = frame[2*h//3:, :]
    elif REGION_OPTION == 'both':
        masked_frame[0:h//3, :] = frame[0:h//3, :]
        masked_frame[2*h//3:, :] = frame[2*h//3:, :]
    else:  # 'full' or any other value
        masked_frame = frame
        
    return masked_frame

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
    idx = np.searchsorted(starts, ts, side='right') - 1
    if idx >= 0 and ts <= np.take(ends, idx):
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

def process_batch(yolo, frames, metadata, saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time, video_fps, output_dir):
    """
    Procesa un lote de frames con YOLO y aplica la lógica de guardado.
    """
    if not frames:
        return saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time

    results_batch = list(yolo.predict(frames, imgsz=640, conf=0.25, iou=0.45, verbose=False))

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
                # Apply region cropping before saving
                h, w = frame_to_save.shape[:2]
                if REGION_OPTION == 'top':
                    cropped = frame_to_save[0:h//3, :]
                elif REGION_OPTION == 'bottom':
                    cropped = frame_to_save[2*h//3:, :]
                elif REGION_OPTION == 'both':
                    top = frame_to_save[0:h//3, :]
                    bottom = frame_to_save[2*h//3:, :]
                    cropped = np.concatenate((top, bottom), axis=0)
                else:  # 'full' or any other value
                    cropped = frame_to_save

                out_path = os.path.join(
                    output_dir,
                    f"{seconds_to_hmsms(sequence_start_time)}__{seconds_to_hmsms(end_time)}.jpg"
                )
                cv2.imwrite(out_path, cropped)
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

def get_video_files(folder_path):
    """Obtiene todos los archivos de video en la carpeta especificada."""
    video_files = []
    for ext in VIDEO_EXTENSIONS:
        pattern = os.path.join(folder_path, f"**/*{ext}")
        video_files.extend(glob.glob(pattern, recursive=True))
        # También buscar en la carpeta raíz
        pattern = os.path.join(folder_path, f"*{ext}")
        video_files.extend(glob.glob(pattern))

    # Remover duplicados y ordenar
    video_files = list(set(video_files))
    video_files.sort()
    return video_files

def process_single_video(video_path, yolo, output_base_dir):
    """Procesa un solo video y guarda los resultados en su carpeta correspondiente."""
    video_name = Path(video_path).stem
    video_output_dir = os.path.join(output_base_dir, video_name)
    rgb_output_dir = os.path.join(video_output_dir, "RGBImages")

    os.makedirs(rgb_output_dir, exist_ok=True)

    print(f"\n=== PROCESANDO VIDEO: {video_name} ===")
    print(f"Ruta: {video_path}")
    print(f"Carpeta de salida: {video_output_dir}")

    start_time = time.time()

    # Iniciar extracción de audio
    audio_process = multiprocessing.Process(
        target=extract_audio_task,
        args=(video_path, AUDIO_PATH, SAMPLE_RATE)
    )
    audio_process.start()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: No se pudo abrir el video: {video_path}")
        return 0, 0.0, ""

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"FPS del video: {video_fps}")
    print(f"Frames totales: {total_frames}")

    speech_starts, speech_ends = np.array([]), np.array([])
    if not DISABLE_VAD:
        print("Cargando modelo de Detección de Actividad de Voz (VAD)...")
        torch.set_num_threads(os.cpu_count() or 1)
        vad_model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False
        ) # type: ignore
        (get_speech_timestamps, _, read_audio, _, _) = utils
        audio_process.join()

        print("Detectando segmentos de voz en el audio...")
        wav = read_audio(AUDIO_PATH, sampling_rate=SAMPLE_RATE)
        speech_segments = get_speech_timestamps(wav, vad_model, sampling_rate=SAMPLE_RATE)

        if speech_segments:
            speech_intervals_sec = sorted(
                [(float(seg["start"]) / SAMPLE_RATE, float(seg["end"]) / SAMPLE_RATE) for seg in speech_segments],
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
            # Procesar el último lote que queda antes de salir
            if frames_to_process:
                saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time = process_batch(
                    yolo, frames_to_process, frame_metadata,
                    saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time,
                    video_fps, rgb_output_dir
                )
            break

        current_timestamp = frame_count / video_fps

        if frame_count % frame_skip_interval == 0:
            if DISABLE_VAD or is_timestamp_in_speech_optimized(current_timestamp, speech_starts, speech_ends):
                masked_frame = apply_region_mask(frame)
                rgb_frame = cv2.cvtColor(masked_frame, cv2.COLOR_BGR2RGB)
                frames_to_process.append(rgb_frame)
                frame_metadata.append({
                    "timestamp": current_timestamp,
                    "original_frame": frame
                })

        if len(frames_to_process) >= BATCH_SIZE:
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

        # Apply region cropping before saving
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

    try:
        if not audio_process.is_alive():
            os.remove(AUDIO_PATH)
            print("Audio temporal eliminado.")
    except OSError as e:
        print(f"No se pudo eliminar el audio temporal: {e}")

    return saved_count, total_time, rgb_output_dir

def hmsms_to_srt_time(hmsms_string):
    """Convierte un string de tiempo HH_MM_SS_MSS a formato SRT HH:MM:SS,mmm."""
    parts = hmsms_string.split('_')
    return f"{parts[0]}:{parts[1]}:{parts[2]},{parts[3]}"

def convert_json_to_srt(json_path, video_name):
    """Convierte el archivo JSON de resultados de OCR a un archivo SRT."""
    print(f"\nConvirtiendo {os.path.basename(json_path)} a formato SRT...")
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Error al leer el archivo JSON: {e}")
        return

    srt_content = []
    for i, result in enumerate(data.get("results", []), 1):
        text = result.get("text", "").strip()
        if not text:
            continue

        image_file = result.get("image_file", "").replace(".jpg", "")
        time_parts = image_file.split('__')
        if len(time_parts) != 2:
            continue

        start_time_str = hmsms_to_srt_time(time_parts[0])
        end_time_str = hmsms_to_srt_time(time_parts[1])

        srt_content.append(str(i))
        srt_content.append(f"{start_time_str} --> {end_time_str}")
        srt_content.append(text + "\n")

    if not srt_content:
        print("No se generó contenido SRT (posiblemente no se encontró texto).")
        return

    srt_path = os.path.join(OUTPUT_BASE_DIR, f"{video_name}.srt")
    try:
        with open(srt_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(srt_content))
        print(f"Archivo SRT guardado exitosamente en: {srt_path}")
    except Exception as e:
        print(f"Error al guardar el archivo SRT: {e}")

def run_gemini_ocr(image_folder_path, video_name):
    """
    Ejecuta OCR en todas las imágenes de una carpeta usando la API de Gemini
    y guarda los resultados en un archivo JSON.
    """
    print(f"\n=== EJECUTANDO OCR CON GEMINI en {image_folder_path} ===")

    # Configurar la API de Gemini
    try:
        # La carga de .env se hace en main()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key == "TU_API_KEY_AQUI":
            print("ERROR: La variable de entorno GEMINI_API_KEY no está configurada.")
            print("Asegúrate de tener un archivo .env con tu clave real en GEMINI_API_KEY.")
            return
        genai.configure(api_key=api_key) # type: ignore
        model = genai.GenerativeModel('gemma-3-27b-it') # type: ignore
    except Exception as e:
        print(f"Error al configurar la API de Gemini: {e}")
        return

    image_files = sorted(os.scandir(image_folder_path), key=lambda e: e.name) if os.path.isdir(image_folder_path) else []
    if not image_files:
        print("No se encontraron imágenes .jpg para procesar.")
        return

    print(f"Se encontraron {len(image_files)} imágenes para procesar con OCR.")

    ocr_results = []
    request_count = 0
    start_time = time.time()

    for image_path in image_files:
        # Control de tasa de peticiones (30 por minuto -> 1 cada 2 segundos)
        if request_count > 0:
            time.sleep(2)

        try:
            print(f"Procesando: {os.path.basename(image_path)}", end="", flush=True)
            img = Image.open(image_path)
            
            response = model.generate_content(["""
System Role: You are an expert OCR (Optical Character Recognition) assistant specialized in accurately extracting text from images.

Task: When I provide an image, detect and extract only the visible text content from the image.

Instructions:

Output only the extracted text — no explanations, metadata, formatting, or extra commentary.

Preserve the original line breaks and text order as closely as possible.

If no text is detected in the image, return nothing (no message, no placeholder).


Output format: Plain text only.
""", img], stream=True)
            response.resolve()

            text_result = response.text.strip() if response.text else ""
            
            print(f" -> Texto encontrado: '{text_result[:30]}...'")

            ocr_results.append({
                "image_file": os.path.basename(image_path),
                "text": text_result
            })
            request_count += 1

        except Exception as e:
            print(f" -> ERROR: {e}")
            ocr_results.append({
                "image_file": os.path.basename(image_path),
                "text": f"ERROR: {str(e)}"
            })

    output_data = {
        "video_name": video_name,
        "results": ocr_results
    }

    json_output_path = os.path.join(os.path.dirname(image_folder_path), f"ocr_results_{video_name}.json")
    try:
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        print(f"\nResultados de OCR guardados en: {json_output_path}")
        # Ahora, convertir el JSON a SRT
        convert_json_to_srt(json_output_path, video_name)
    except Exception as e:
        print(f"Error al guardar el archivo JSON: {e}")

    end_time = time.time()
    print(f"Proceso de OCR con Gemini finalizado en {end_time - start_time:.2f} segundos.")

def run_ollama_ocr(image_folder_path, video_name):
    """
    Ejecuta OCR en todas las imágenes de una carpeta usando un servidor local de Ollama
    y guarda los resultados en un archivo JSON.
    """
    print(f"\n=== EJECUTANDO OCR CON OLLAMA en {image_folder_path} ===")

    image_files = sorted(os.scandir(image_folder_path), key=lambda e: e.name) if os.path.isdir(image_folder_path) else []
    if not image_files:
        print("No se encontraron imágenes .jpg para procesar.")
        return

    print(f"Se encontraron {len(image_files)} imágenes para procesar con OCR.")

    ocr_results = []
    start_time = time.time()

    for image_path in image_files:
        try:
            print(f"Procesando: {os.path.basename(image_path.path)}", end="", flush=True)

            with open(image_path.path, 'rb') as img_file:
                img_data = img_file.read()
            img_base64 = base64.b64encode(img_data).decode('utf-8')

            payload = {
                "model": "qwen2.5vl:3b",
                "prompt": """System Role: You are an expert OCR (Optical Character Recognition) assistant specialized in accurately extracting text from images.

Task: When I provide an image, detect and extract only the visible text content from the image.

Instructions:

Output only the extracted text — no explanations, metadata, formatting, or extra commentary.

Preserve the original line breaks and text order as closely as possible.

If no text is detected in the image, return nothing (no message, no placeholder).

Output format: Plain text only.""",
                "images": [img_base64]
            }

            response = requests.post(
                "http://localhost:11434/api/generate",
                headers={"Content-Type": "application/json"},
                data=json.dumps(payload),
                stream=True
            )
            response.raise_for_status()

            text_result = ""
            for line in response.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    if "response" in data:
                        text_result += data["response"]
            
            text_result = text_result.strip()
            print(f" -> Texto encontrado: '{text_result[:30]}...'")

            ocr_results.append({
                "image_file": os.path.basename(image_path.path),
                "text": text_result
            })

        except requests.exceptions.RequestException as e:
            print(f" -> ERROR de conexión: {e}")
            print("Asegúrate de que el servidor de Ollama esté en ejecución en http://localhost:11434")
            break # Detener el proceso si no se puede conectar
        except Exception as e:
            print(f" -> ERROR: {e}")
            ocr_results.append({
                "image_file": os.path.basename(image_path.path),
                "text": f"ERROR: {str(e)}"
            })

    output_data = {
        "video_name": video_name,
        "results": ocr_results
    }

    json_output_path = os.path.join(os.path.dirname(image_folder_path), f"ocr_results_{video_name}.json")
    try:
        with open(json_output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=4)
        print(f"\nResultados de OCR guardados en: {json_output_path}")
        convert_json_to_srt(json_output_path, video_name)
    except Exception as e:
        print(f"Error al guardar el archivo JSON: {e}")

    end_time = time.time()
    print(f"Proceso de OCR con Ollama finalizado en {end_time - start_time:.2f} segundos.")


def run_ocr_on_video_folder(video_folder_path):
    """Ejecuta googleDocsOCR.exe en la carpeta del video procesado."""
    print(f"\n=== EJECUTANDO OCR en {video_folder_path} ===")

    try:
        # Ejecutar googleDocsOCR.exe en el contexto de la carpeta del video
        ocr_process = subprocess.run(
            ["googleDocsOCR.exe"],
            cwd=video_folder_path,
            capture_output=True,
            text=True,
            timeout=3000  # 5 minutos timeout
        )

        if ocr_process.returncode == 0:
            print(f"OCR completado exitosamente para {video_folder_path}")
            if ocr_process.stdout:
                print(f"Output OCR: {ocr_process.stdout}")
            copyfile(
                os.path.join(video_folder_path, "subtitulo.srt"),
                os.path.join(OUTPUT_BASE_DIR, f"{Path(video_folder_path).name}.srt")
            )
        else:
            print(f"Error en OCR para {video_folder_path}")
            if ocr_process.stderr:
                print(f"Error Output: {ocr_process.stderr}")

    except subprocess.TimeoutExpired:
        print(f"Timeout en OCR para {video_folder_path}")
    except FileNotFoundError:
        print(f"ERROR: googleDocsOCR.exe no encontrado")
    except Exception as e:
        print(f"Error ejecutando OCR: {e}")

def main():
    """Función principal que orquesta el procesamiento de múltiples videos."""
    load_dotenv()  # Cargar variables de entorno desde .env
    print("=== SISTEMA DE PROCESAMIENTO BATCH DE VIDEOS ===")
    print(f"Carpeta de videos: {VIDEO_FOLDER}")
    print(f"Carpeta base de salida: {OUTPUT_BASE_DIR}")

    # Crear carpeta base de salida
    os.makedirs(VIDEO_FOLDER, exist_ok=True)
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)

    # Obtener todos los archivos de video
    video_files = get_video_files(VIDEO_FOLDER)
    if not video_files:
        print(f"No se encontraron archivos de video en {VIDEO_FOLDER}")
        print(f"Formatos soportados: {', '.join(VIDEO_EXTENSIONS)}")
        return

    print(f"Se encontraron {len(video_files)} archivos de video:")
    for i, video_file in enumerate(video_files, 1):
        print(f"  {i}. {os.path.basename(video_file)}")

    # Cargar modelo YOLO una vez
    print("\nCargando modelo YOLO...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Usando dispositivo: {device.upper()}")
    yolo = YOLO(model=YOLO_MODEL)
    yolo.to(device)

    # Procesar cada video
    total_videos_processed = 0
    total_images_saved = 0
    total_time = 0

    for i, video_file in enumerate(video_files, 1):
        print(f"\n" + "="*60)
        print(f"PROCESANDO VIDEO {i}/{len(video_files)}")
        print("="*60)

        try:
            # Procesar video
            saved_count, video_time, rgb_output_dir = process_single_video(video_file, yolo, OUTPUT_BASE_DIR)

            video_name = Path(video_file).stem

            if saved_count > 0:
                total_videos_processed += 1
                total_images_saved += saved_count
                total_time += video_time

                # Obtener la carpeta del video procesado
                video_folder_path = os.path.join(OUTPUT_BASE_DIR, video_name)

                # Ejecutar el motor de OCR seleccionado
                if OCR_ENGINE == 'gemini':
                    run_gemini_ocr(rgb_output_dir, video_name)
                elif OCR_ENGINE == 'ollama':
                    run_ollama_ocr(rgb_output_dir, video_name)
                elif OCR_ENGINE == 'google_docs':
                    run_ocr_on_video_folder(video_folder_path)
                else:
                    print(f"ADVERTENCIA: Motor de OCR '{OCR_ENGINE}' no reconocido. Saltando paso de OCR.")
            else:
                print(f"Video {video_name} no generó imágenes (posiblemente no tiene texto detectable)")

        except Exception as e:
            video_name = Path(video_file).stem
            print(f"ERROR procesando {video_name}: {e}")
            continue

    # Resumen final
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
    # Necesario para que multiprocessing funcione correctamente en Windows
    multiprocessing.freeze_support()
    main()
