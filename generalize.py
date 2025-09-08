import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def generate_plate_image(text, size=(200, 60), font_path="C:/font/hy헤드라인m-yoond1004.ttf"):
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

def paste_plate_on_image(base_img, plate_img, box):
    """plate_img를 box 좌표에 맞게 변형하여 base_img에 붙이기"""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1

    # 번호판 이미지 리사이즈 및 왜곡 처리
    plate_resized = cv2.resize(plate_img, (width, height))
    
    # 영역 덮기
    base_img[y1:y2, x1:x2] = plate_resized
    return base_img

# 예시 이미지와 번호판 좌표
img = cv2.imread("C:/ml/deep/yolov11/dataset/test/images/IMG_2663_jpg.rf.b0f63c12bd5519883639a06e923d643a.jpg")  # 차량 이미지
bbox = (100, 200, 300, 260)  # 예시 번호판 위치

new_text = "12가 3456"
plate = generate_plate_image(new_text, size=(200, 60), font_path="C:/font/hy헤드라인m-yoond1004.ttf")
img_result = paste_plate_on_image(img, plate, bbox)

cv2.imwrite("result.jpg", img_result)
cv2.imshow("Result", img_result)
cv2.waitKey(0)
cv2.destroyAllWindows()