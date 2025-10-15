import os
import glob
import json
from config import VIDEO_EXTENSIONS, OUTPUT_BASE_DIR
from utils import hmsms_to_srt_time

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
