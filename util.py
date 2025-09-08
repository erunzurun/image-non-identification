import cv2
import numpy as np
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def Mosaic(img, bboxes, n):
    for bbox in bboxes:
        x1, y1, x2, y2 = np.round(bbox).astype(int)
        if x2 - x1 < n or y2 - y1 < n:
            continue
        roi = img[y1:y2, x1:x2]
        roi = cv2.resize(roi, ((x2 - x1)//n, (y2 - y1)//n), interpolation=cv2.INTER_AREA)
        roi = cv2.resize(roi, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        img[y1:y2, x1:x2] = roi
    return img

def Blur(img, bboxes, ksize):
    for bbox in bboxes:
        x1, y1, x2, y2 = np.round(bbox).astype(int)
        if x2 - x1 < 5 or y2 - y1 < 5:
            continue
        roi = img[y1:y2, x1:x2]
        blurred = cv2.GaussianBlur(roi, (ksize, ksize), 0)
        img[y1:y2, x1:x2] = blurred
    return img

def DrawRectImg(img, bboxes, face_ids):
    rect_color = (0, 0, 255) # BGR
    rect_thickness = 2 # 이미지 사이즈에 맞게 조절해야할지도
    font_scale = 1 # 위와 동일
    font_color = (0, 0, 255) # BGR
    font_thickness = 1 # 위와 동일
    
    for (bbox, face_id) in zip(bboxes, face_ids):
        if face_id != 'unknown':
            # bbox: x0, y0, x1, y1
            bbox = np.array(bbox, dtype=np.float64)
            bbox = np.round(bbox).astype(int)
            cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                            rect_color, rect_thickness)
            cv2.putText(img, face_id, (bbox[0], bbox[1]-5),
                            1, font_scale, font_color, font_thickness)
    img_draw = img

    return img_draw

def generate_plate_image(text, size=(200, 60), font_path=['FONT_PATH']):
    """텍스트 번호판 이미지 생성 (Pillow 최신버전 대응)"""
    plate_img = Image.new("RGB", size, (255, 255, 255))  # 흰 배경
    draw = ImageDraw.Draw(plate_img)
    try:
        font = ImageFont.truetype(font_path, 32)
    except:
        font = ImageFont.load_default()

    # textbbox로 텍스트 사이즈 계산
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    text_position = ((size[0] - text_width) // 2, (size[1] - text_height) // 2)

    draw.text(text_position, text, font=font, fill=(0, 0, 0))
    return np.array(plate_img)

def paste_plate_on_image(base_img, plate_img, bboxes):
    """plate_img를 box 좌표에 맞게 변형하여 base_img에 붙이기"""
    for bbox in bboxes:
        x1, y1, x2, y2 = np.round(bbox).astype(int)
        width, height = x2 - x1, y2 - y1

        # 번호판 이미지 리사이즈 및 왜곡 처리
        plate_resized = cv2.resize(plate_img, (width, height))
        
        # 영역 덮기
        base_img[y1:y2, x1:x2] = plate_resized
    return base_img

def black_mask(base_img, plate_img, bboxes):
    """plate_img를 box 좌표에 맞게 변형하여 base_img에 붙이기"""
    for bbox in bboxes:
        x1, y1, x2, y2 = np.round(bbox).astype(int)
        width, height = x2 - x1, y2 - y1

        # 번호판 이미지 리사이즈 및 왜곡 처리
        plate_resized = cv2.resize(plate_img, (width, height))
        
        # 영역 덮기
        base_img[y1:y2, x1:x2] = plate_resized
    return base_img
