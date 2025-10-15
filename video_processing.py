import cv2
import numpy as np
import os
from utils import seconds_to_hmsms
from config import REGION_OPTION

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
            frame_to_save = frame_with_boxes

        last_detection_areas = current_detection_areas

    return saved_count, is_in_detection_sequence, last_detection_areas, frame_to_save, sequence_start_time
