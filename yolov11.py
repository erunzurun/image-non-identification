from ultralytics import YOLO

def train_main():
    # 모델 로드
    model = YOLO("C:/ml/deep/yolov11/weights/yolo11m.pt")

    # 모델 학습
    train_results = model.train(
        data="C:/ml/deep/yolov11/dataset/carplate.yaml",  # Dataset YAML 파일 경로
        epochs=100,                                       # 학습 epoch 수
        imgsz=640,                                        # 입력 이미지 크기
        device='cuda:0'                                   # GPU 사용
    )

    # # 검증 (val 이미지셋 기준)
    # metrics = model.val()

    # # 예측 수행
    # results = model("C:/ml/deep/yolov11/result/train/image.jpg")
    # results[0].show()

    # # 모델 ONNX로 내보내기
    # path = model.export(format="onnx")
    # print(f"모델이 ONNX로 저장된 경로: {path}")

if __name__ == "__main__":
    train_main()

