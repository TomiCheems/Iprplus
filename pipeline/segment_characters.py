"""OCR/color classification followed by traditional character segmentation."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from plate_recognition.plate_rec import init_model, get_plate_result
from classical_characters import process


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ocr-weights', type=Path, default=Path(__file__).parent/'weights/plate_rec_color.pth')
    a = p.parse_args()
    torch.set_num_threads(4)
    model = init_model(torch.device('cpu'), str(a.ocr_weights), True)
    files = [a.source] if a.source.is_file() else sorted(f for f in a.source.rglob('*') if f.suffix.lower() in ('.png','.jpg','.jpeg','.bmp'))
    report = []
    for f in files:
        image = cv2.imdecode(np.fromfile(str(f),np.uint8),cv2.IMREAD_COLOR)
        if image is None:
            report.append({'source': str(f), 'status':'rejected', 'reason':'unreadable'})
            continue
        with torch.inference_mode():
            text, probabilities, color, confidence = get_plate_result(image,torch.device('cpu'),model,True)
            height, width = image.shape[:2]
            if color == '黄色' and 1.25 <= width/height < 2.4 and len(text) != 7:
                lower = image[height//3:]
                upper = cv2.resize(image[:height*5//12], (width, lower.shape[0]))
                candidate, scores, _, _ = get_plate_result(
                    np.hstack((upper,lower)),torch.device('cpu'),model,True)
                if len(candidate)==7:
                    text, probabilities = candidate, scores
        character_score = float(min(probabilities, default=0))
        review_reasons = []
        if confidence < .65:
            review_reasons.append('low_color_score')
        if character_score < .70:
            review_reasons.append('low_character_score')
        metadata = {
            'source': str(f.resolve()), 'plate_text': text, 'plate_color': color,
            'color_score': float(confidence), 'min_character_score': character_score,
            'review_reasons': review_reasons,
        }
        target = a.output/f.stem
        try:
            records = process(f,target,text,color)
            status = 'review_candidate' if review_reasons else 'automatic_candidate'
            report.append({**metadata, 'status': status, 'count': len(records), 'output': str(target.resolve())})
        except ValueError as error:
            rejected = {**metadata,'status':'rejected','reason':str(error)}
            if (target/'foreground_mask.png').is_file():
                rejected['mask_output'] = str(target.resolve())
                rejected['mask_kind'] = (target/'mask_kind.txt').read_text(encoding='utf-8')
            report.append(rejected)
        print(json.dumps(report[-1],ensure_ascii=True))
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'batch_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')

if __name__ == '__main__':
    main()
