# Video Subtitle Generator

Este proyecto es una herramienta de procesamiento de video que genera subtítulos automáticamente en formato SRT. Utiliza modelos de detección de texto (YOLO) y varios motores de Reconocimiento Óptico de Caracteres (OCR) para extraer texto de los videos.

## Características

- **Detección de Texto con YOLO:** Utiliza un modelo YOLO para detectar texto en los fotogramas del video.
- **Múltiples Motores de OCR:** Soporta varios motores de OCR, incluyendo:
    - Google Gemini
    - Ollama (Usar modelos con soporte multimodal - recomendable Qwen 3 vl)
    - Google Docs OCR (a través de una herramienta externa)
    - LightOnOCR
- **Detección de Actividad de Voz (VAD):** Utiliza TenVad o Silero VAD para procesar solo los segmentos del video que contienen voz, mejorando la eficiencia.
- **Procesamiento por Lotes:** Permite procesar múltiples videos de una carpeta.
- **Interfaz Web con Gradio:** Ofrece una interfaz web fácil de usar para procesar videos individualmente.
- **Selección de Región de Interés:** Permite enfocar el procesamiento en una región específica del fotograma (superior, inferior, o pantalla completa).

## Requisitos

- Python 3.8+
- ffmpeg
- PyTorch
- Dependencias de Python listadas en `requirements.txt` (este archivo no existe, pero se pueden instalar con pip)

## Instalación

1.  **Clona el repositorio:**
    ```bash
    git clone https://github.com/yoshi70001/OCR-subanimaTool.git
    cd OCR-subanimaTool
    ```

2.  **Instala ffmpeg:**
    Asegúrate de que `ffmpeg` esté instalado y accesible en el PATH de tu sistema.

3.  **Instala las dependencias de Python:**
    ```bash
    pip install torch torchvision torchaudio  //verifica que version necesitas sea cpu o gpu
    pip install ultralytics opencv-python python-dotenv gradio requests Pillow
    pip install transformers # para LightOnOCR
    ```

## Configuración

1.  **Crea un archivo `.env`:**
    Crea un archivo llamado `.env` en la raíz del proyecto.

2.  **Configura la API de Gemini (opcional):**
    Si planeas usar el motor de OCR de Gemini, agrega tu API key al archivo `.env`:
    ```
    GEMINI_API_KEY="TU_API_KEY_AQUI"
    ```

3.  **Configura los parámetros en `config.py`:**
    - `VIDEO_FOLDER`: La carpeta que contiene los videos a procesar.
    - `OUTPUT_BASE_DIR`: La carpeta donde se guardarán los resultados.
    - `YOLO_MODEL`: El modelo de YOLO a utilizar.
    - `OCR_ENGINE`: El motor de OCR a utilizar ('gemini', 'ollama', 'google_docs', 'LightOnOCR').
    - `VAD_ENGINE`: El motor de VAD a utilizar ('silero', 'ten_vad').
    - `REGION_OPTION`: La región de la pantalla a procesar ('top', 'bottom', 'both', 'full').
    - Otros parámetros de configuración.

## Uso

### Procesamiento por Lotes

Para procesar todos los videos de la carpeta configurada en `config.py`, ejecuta el siguiente comando:

```bash
python main.py
```

### Interfaz Web

Para lanzar la interfaz web de Gradio, ejecuta:

```bash
python app.py
```

Luego, abre tu navegador y ve a la dirección URL que se muestra en la consola (generalmente `http://127.0.0.1:7860`).

## Motores de OCR Soportados

- **`gemini`**: Utiliza la API de Google Gemini. Requiere una API key.
- **`ollama`**: Utiliza un servidor local de Ollama. Asegúrate de que el servidor esté en ejecución.
- **`google_docs`**: Utiliza una herramienta externa `googleDocsOCR.exe`.
- **`LightOnOCR`**: Utiliza el modelo LightOnOCR-1B-1025 de Hugging Face.

## Motores de VAD Soportados

- **`silero`**: Utiliza el modelo Silero VAD.
- **`ten_vad`**: Utiliza la implementación de TenVad.

## Orígenes

- **Modelo YOLO:** Los modelos `model_large.pt` y `model_nano.pt` provienen de una carpeta privada de OneDrive [Modelos](https://1drv.ms/f/c/42674102ec3bb3c9/IgBLVPlo8pbMS4ePm8xzy1NNAUEGqqu6dJOPKUPH8sY5ovU?e=eMPxbJ ).
- **googleDocsOCR:** El motor de OCR `googleDocsOCR` se basa en el proyecto de código abierto [yoshi70001/ocr_google](https://github.com/yoshi70001/ocr_google).
