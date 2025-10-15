# -------------------------------------------------
# Parámetros de configuración
# -------------------------------------------------
VIDEO_FOLDER = r"./videos"  # Carpeta que contiene los videos a procesar
OUTPUT_BASE_DIR = "./videoProcesados"  # Carpeta base para todos los resultados
AUDIO_PATH   = "temp_audio.wav"
SAMPLE_RATE  = 16000
YOLO_MODEL   = "model_nano.pt"
PROCESSING_FPS = 5
BATCH_SIZE = 16
DISABLE_VAD = False

# Selector de motor VAD: 'silero' o 'ten_vad'
VAD_ENGINE = 'ten_vad'

# Parámetros para TenVAD
TEN_VAD_THRESHOLD = 0.5
TEN_VAD_HOP_SIZE = 256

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
