from ultralytics import YOLO
from util import Mosaic, DrawRectImg, Blur, generate_plate_image, paste_plate_on_image
from args import Args
import cv2
from PIL import Image
import torch
import torchvision
import numpy as np
from time import time

def init(args):
    model_args = {}
    # 초기에 불러올 모델
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model_args['Device'] = device
    if args['DEBUG_MODE']:
        print('Running on device : {}'.format(device))

    return model_args

# def ProcessImage(img, args, model_args):
    
def ProcessImage(img, model, args, model_args):

    process_target = args['PROCESS_TARGET']
    ksize = args['BLUR_SIZE']
    # image_path = args['IMAGE_DIR']
    # img = cv2.imread(image_path)
    results = model(img)
    bboxes = results[0].boxes.xyxy.cpu().numpy()  # (N, 4)
    # classes = results[0].boxes.cls.cpu().numpy()  

    # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    
    # Mosaic
    #####################################################################유저 파라미터 n #######################
    if args['METHODS'] == "Mosaic":
        processed_img = Mosaic(img, bboxes, n=args['MOSAIC_NUMBER'])

    # Blur
    #####################################################################유저 파라미터 ksize #######################
    elif args['METHODS'] == "Blur":
        processed_img = Blur(img, bboxes, ksize)

    # Generalize
    #####################################################################유저 파라미터 font_path #######################
    # new_text = "00가 0000"
    # plate = generate_plate_image(new_text, size=(200, 60), font_path="C:/font/hy헤드라인m-yoond1004.ttf")
    elif args['METHODS'] == "Generalize":
        plate = cv2.imread("C:/ml/deep/yolov11/result/sample_plate/plate_sample.png")
        processed_img = paste_plate_on_image(img, plate, bboxes)

    # BlackMask
    #####################################################################유저 파라미터 font_path #######################
    elif args['METHODS'] == "BlackMask":
        plate = cv2.imread("C:/ml/deep/yolov11/result/sample_plate/blackmask.png")
        processed_img = paste_plate_on_image(img, plate, bboxes)


    # print("탐지된 객체 수:", len(results[0].boxes))
    # print("탐지된 클래스:", results[0].boxes.cls.tolist())

    return processed_img

def test_main(args):
    model_args = init(args)
    # 학습된 모델 로드
    # yolov11n -> train25
    # yolov11m -> train27
    # yolov11x -> train26

    model = YOLO("C:/ml/deep/yolov11/runs/detect/train25/weights/best.pt")

    # 테스트할 이미지 경로
    

    # print(results[0].boxes.xyxy[0])
    # print(results[0].boxes.cls)
    # print(results[0].boxes.conf)

    if args['PROCESS_TARGET'] == 'Image':

        image_path = args['IMAGE_DIR']
        img = cv2.imread(image_path)

        # results = model(image_path)
        # bboxes = results[0].boxes.xyxy.cpu().numpy()  # (N, 4)
        # classes = results[0].boxes.cls.cpu().numpy()  # (N,)

        processed_img = ProcessImage(img, model, args, model_args)


        # 결과 이미지 저장 (자동 생성된 디렉토리에 저장됨)
        cv2.imwrite(args['SAVE_DIR'] + '/processed.jpg', processed_img)


    elif args['PROCESS_TARGET'] == 'Video':
        video_path = args['VIDEO_DIR']
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video file!")
            exit()

        # 원본 정보 가져오기
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        target_width = args.get('VIDEO_WIDTH', original_width)
        target_height = args.get('VIDEO_HEIGHT', original_height)

        # 목표 FPS 설정 (예: 60 FPS)
        target_fps = original_fps
        frame_ratio = target_fps / original_fps

        print(f"Original FPS: {original_fps}, Target FPS: {target_fps}")
        ###########################################################################

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args['SAVE_DIR'] + '/output.mp4', fourcc, target_fps, (args['VIDEO_WIDTH'], args['VIDEO_HEIGHT']))

        start = time()
        video = torchvision.io.VideoReader(video_path, stream = 'video')
        video.set_current_stream('video')

        first_frame = next(iter(video))  # 첫 번째 프레임 가져오기
        img = first_frame['data'].permute(1, 2, 0).cpu().numpy()  # (C, H, W) → (H, W, C) 변환
        
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8)

        img = cv2.resize(img, (target_width, target_height))

        # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        prev_frame = img.copy()  # 원본 색상 유지
        processed_prev_frame = ProcessImage(img, model, args, model_args)
        out.write(processed_prev_frame)  # 첫 번째 프레임 저장

        for frame in video:
            img = frame['data']

            # 1. (C, H, W) → (H, W, C) 변환, GPU에서 CPU로 이동 후 NumPy 배열로 변환
            img = img.permute(1, 2, 0).cpu().numpy()  # (채널, 높이, 너비) → (높이, 너비, 채널)

            # 2. float 타입이라면 [0,1] 범위를 [0,255]로 변환
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8)

            img = cv2.resize(img, (target_width, target_height))

            # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img_copy = img.copy()  # 원본 보존
            processed_img = ProcessImage(img, model, args, model_args)  #  모자이크 적용

            #######프레임 늘리고 비어있는 프레임 채우기#####################
            # for i in range(1, int(frame_ratio)):
            #     alpha = i / frame_ratio
            #     interpolated_frame = cv2.addWeighted(prev_frame, 1 - alpha, img_copy, alpha, 0)
            #     interpolated_frame = np.clip(interpolated_frame, 0, 255).astype(np.uint8)
            #     interpolated_frame = ProcessImage(interpolated_frame, model, args, model_args)
            #     out.write(interpolated_frame)

            out.write(processed_img)  # 원본 프레임 저장
            # prev_frame = img_copy  # 이전 프레임 업데이트

            # out.write(img)

        out.release()

    # 결과 정보 출력



if __name__ == "__main__":
    print("CUDA Available:", torch.cuda.is_available())
    print("CUDA Version:", torch.version.cuda)
    print("PyTorch Built with CUDA:", torch.backends.cudnn.enabled)

    args = Args().params  # 기본 설정 가져오기

    args['MOSAIC_NUMBER'] = 5  # 비디오로 변경
    args['BLUR_SIZE'] = 25  # 홀수

    args['METHODS'] = "Blur" # 처리 방식(Mosaic, Blur, BlackMask, Generalize)

    args['IMAGE_DIR'] = "C:/ml/deep/yolov11/dataset/test/images/KakaoTalk_20250515_154129564.png"  # 출력 폴더 변경
    args['VIDEO_DIR'] = 'C:/ml/deep/yolov11/dataset/video/test/numberplate_sample.mp4'  # 출력 폴더 변경
    args['SAVE_DIR'] = f"C:/ml/deep/yolov11/result/test/{args['METHODS']}"  # 출력 폴더 변경
    args['PROCESS_TARGET'] = 'Image'  # Image or Video
    args['FONT_PATH'] = "C:/font/hy헤드라인m-yoond1004.ttf" # 폰트 경로
    


    if args['PROCESS_TARGET'] == 'Video':

        #####입력되는 영상의 이미지로 결과 출력########################
        video_path = args['VIDEO_DIR']
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video file!")
            exit()

        #OpenCV를 사용하여 비디오 해상도 가져오기
        video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        args['VIDEO_WIDTH'] = video_width
        args['VIDEO_HEIGHT'] = video_height

        print(f"Detected video resolution: {video_width}x{video_height}")

    test_main(args)
