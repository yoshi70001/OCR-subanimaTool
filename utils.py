def hms_to_seconds(hms_string):
    """Convierte un string de tiempo HH:MM:SS a segundos."""
    try:
        parts = hms_string.split(':')
        h = int(parts[0])
        m = int(parts[1])
        s = int(parts[2])
        return h * 3600 + m * 60 + s
    except (ValueError, IndexError):
        print(f"Formato de tiempo no válido: {hms_string}. Se usará 0.")
        return 0

def seconds_to_hmsms(seconds):
    """Convierte segundos a un string HH_MM_SS_MSS."""
    if not isinstance(seconds, (int, float)):
        return "00_00_00_000"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}_{m:02d}_{s:02d}_{ms:03d}"

def hmsms_to_srt_time(hmsms_string):
    """Convierte un string de tiempo HH_MM_SS_MSS a formato SRT HH:MM:SS,mmm."""
    parts = hmsms_string.split('_')
    return f"{parts[0]}:{parts[1]}:{parts[2]},{parts[3]}"
