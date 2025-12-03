import os
import time
import json
import base64
import requests
import subprocess
from shutil import copyfile
from pathlib import Path
from PIL import Image
import google.generativeai as genai
from file_handler import convert_json_to_srt
from config import OUTPUT_BASE_DIR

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
                "model": "qwen3-vl:4b-instruct",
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

def run_lightonocr_ocr(image_folder_path, video_name):
    """
    Ejecuta OCR en todas las imágenes de una carpeta usando LightOnOCR-1B-1025 de Hugging Face
    y guarda los resultados en un archivo JSON.
    """
    print(f"\n=== EJECUTANDO OCR CON LightOnOCR-1B-1025 en {image_folder_path} ===")

    try:
        from transformers import AutoModel, AutoProcessor
        import torch
    except ImportError:
        print("ERROR: Se requieren las bibliotecas 'transformers' y 'torch'")
        print("Instala con: pip install transformers torch pillow")
        return

    image_files = sorted([f for f in os.scandir(image_folder_path) if f.is_file()], key=lambda e: e.name)
    if not image_files:
        print("No se encontraron imágenes .jpg para procesar.")
        return

    print(f"Se encontraron {len(image_files)} imágenes para procesar con OCR.")

    # Cargar el modelo y procesador
    try:
        print("Cargando modelo LightOnOCR-1B-1025...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Usando dispositivo: {device}")
        
        processor = AutoProcessor.from_pretrained("lightonai/LightOnOCR-1B-1025", trust_remote_code=True)
        model = AutoModel.from_pretrained("lightonai/LightOnOCR-1B-1025", trust_remote_code=True).to(device)
        model.eval()
        print("Modelo cargado exitosamente.")
    except Exception as e:
        print(f"Error al cargar el modelo LightOnOCR: {e}")
        print("Asegúrate de tener acceso al modelo en Hugging Face")
        return

    ocr_results = []
    start_time = time.time()

    for image_path in image_files:
        try:
            print(f"Procesando: {os.path.basename(image_path.path)}", end="", flush=True)

            # Cargar imagen
            img = Image.open(image_path.path).convert("RGB")
            
            # Construir el prompt manualmente
            prompt = "<|im_start|>system<|im_end|>\n<|im_start|>user\n<|image_pad|><|im_end|>\n<|im_start|>assistant\n"

            # Preprocesar la imagen y el texto por separado
            image_inputs = processor(images=img, return_tensors="pt").to(device)
            text_inputs = processor.tokenizer(prompt, return_tensors="pt").to(device)
            
            # Combinar las entradas
            inputs = {**image_inputs, **text_inputs}

            # Generar el texto
            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=512)
                text_result = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            
            print(f" -> Texto encontrado: '{text_result[:30]}...'")

            ocr_results.append({
                "image_file": os.path.basename(image_path.path),
                "text": text_result
            })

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
        # Suponiendo que convert_json_to_srt existe y funciona como se espera
        # convert_json_to_srt(json_output_path, video_name) 
    except Exception as e:
        print(f"Error al guardar el archivo JSON: {e}")

    end_time = time.time()
    print(f"Proceso de OCR con LightOnOCR finalizado en {end_time - start_time:.2f} segundos.")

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