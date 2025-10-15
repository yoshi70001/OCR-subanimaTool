import subprocess
import numpy as np
import torch
import os
from config import AUDIO_PATH, SAMPLE_RATE, TEN_VAD_HOP_SIZE, TEN_VAD_THRESHOLD
from ten_vad import TenVad

def get_speech_timestamps_tenvad(video_path):
    """Extrae audio directamente de un video y usa TenVad para detectar segmentos de voz."""
    print("Iniciando detección de voz con TenVad...")
    cmd = [
        'ffmpeg', '-i', video_path,
        '-f', 's16le',
        '-acodec', 'pcm_s16le',
        '-ar', str(SAMPLE_RATE),
        '-ac', '1',
        '-'
    ]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    audio_bytes = process.stdout.read() # type: ignore
    audio_data = np.frombuffer(audio_bytes, dtype=np.int16)
    audio_data = audio_data.astype(np.int16)

    vad = TenVad(hop_size=TEN_VAD_HOP_SIZE, threshold=TEN_VAD_THRESHOLD)
    
    voice_segments = []
    current_segment = None

    for i in range(0, len(audio_data) - TEN_VAD_HOP_SIZE, TEN_VAD_HOP_SIZE):
        frame = audio_data[i:i + TEN_VAD_HOP_SIZE]
        _, flag = vad.process(frame)
        timestamp = i / SAMPLE_RATE
        
        if flag:
            if current_segment is None:
                current_segment = {'start': timestamp}
        else:
            if current_segment is not None:
                current_segment['end'] = timestamp
                voice_segments.append(current_segment)
                current_segment = None
    
    if current_segment is not None:
        current_segment['end'] = len(audio_data) / SAMPLE_RATE
        voice_segments.append(current_segment)

    speech_starts, speech_ends = np.array([]), np.array([])
    if voice_segments:
        speech_starts = np.array([s['start'] for s in voice_segments])
        speech_ends = np.array([s['end'] for s in voice_segments])
        print(f"Se encontraron {len(voice_segments)} segmentos de voz con TenVad.")

    return speech_starts, speech_ends

def extract_audio_task(video_path):
    """Función para ejecutar ffmpeg en un proceso separado."""
    print("Iniciando extracción de audio en segundo plano...")
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-ac", "1", "-ar", str(SAMPLE_RATE), AUDIO_PATH
    ]
    subprocess.run(ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("Extracción de audio finalizada.")

def get_speech_timestamps_silero():
    """Carga el modelo Silero-VAD y detecta segmentos de voz desde un archivo."""
    print("Cargando modelo de Detección de Actividad de Voz (VAD)...")
    torch.set_num_threads(os.cpu_count() or 1)
    vad_model, utils = torch.hub.load(
        repo_or_dir='snakers4/silero-vad',
        model='silero_vad',
        force_reload=False
    ) # type: ignore
    (get_speech_timestamps, _, read_audio, _, _) = utils

    print("Detectando segmentos de voz en el audio...")
    wav = read_audio(AUDIO_PATH, sampling_rate=SAMPLE_RATE)
    speech_segments = get_speech_timestamps(wav, vad_model, sampling_rate=SAMPLE_RATE)

    speech_starts, speech_ends = np.array([]), np.array([])
    if speech_segments:
        speech_intervals_sec = sorted(
            [(float(seg["start"]) / SAMPLE_RATE, float(seg["end"]) / SAMPLE_RATE) for seg in speech_segments],
            key=lambda x: x[0]
        )
        speech_starts = np.array([s[0] for s in speech_intervals_sec])
        speech_ends = np.array([s[1] for s in speech_intervals_sec])
        print(f"Se encontraron {len(speech_intervals_sec)} segmentos de voz.")
    
    return speech_starts, speech_ends

def is_timestamp_in_speech_optimized(ts: float, starts: np.ndarray, ends: np.ndarray) -> bool:
    """Usa búsqueda binaria para verificar si el timestamp está en un intervalo de voz."""
    idx = np.searchsorted(starts, ts, side='right') - 1
    if idx >= 0 and ts <= np.take(ends, idx):
        return True
    return False
