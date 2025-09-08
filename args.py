import torch
import argparse

class Args(object):
    parser = argparse.ArgumentParser(description='Arguments for Unknown mosaic')
    parser.add_argument('--process_target', type=str, default='Image', help='Image, Video, Cam')
    parser.add_argument('--image_dir', default="C:/ml/deep/yolov11/dataset/test/images/101_jpg.rf.45442a5299aefa97ebe75908e13c245f.jpg", help='Directory to image')
    parser.add_argument('--video_dir', default='C:/ml/deep/yolov11/dataset/video/test/numberplate_sample.mp4', help='Directory to video')
    parser.add_argument('--device', type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument('--debug_mode', type=bool, default=False, help='print on off')
    parser.add_argument('--save_dir', default='./saved', help='Directory to save model')
    parser.add_argument('--video_width', type=int, default=None, help='video width')
    parser.add_argument('--video_height', type=int, default=None, help='video height')
    parser.add_argument('--mosaic_number', type=int, default=10, help='mosaic number')
    parser.add_argument('--blur_size', type=int, default=25, help='blur_size')
    parser.add_argument('--font_path', default="C:/font/hy헤드라인m-yoond1004.ttf", help='font_path')
    parser.add_argument('--methods', default="Blur", help='process method')
    # parser.add_argument('--input_mode', type=str, default='tv', help='cv2, PIL, tv: torchvision')


    parse = parser.parse_args()
    params = {
        "PROCESS_TARGET": parse.process_target,
        "IMAGE_DIR": parse.image_dir, 
        "VIDEO_DIR": parse.video_dir,
        "DEVICE": parse.device,
        "SAVE_DIR": parse.save_dir,
        "DEBUG_MODE": parse.debug_mode,
        "VIDEO_WIDTH": parse.video_width,
        "VIDEO_HEIGHT": parse.video_height,
        "MOSAIC_NUMBER": parse.mosaic_number,
        "BLUR_SIZE": parse.blur_size,
        "FONT_PATH": parse.font_path,
        "METHODS": parse.methods,
        # "INPUT_MODE": parse.input_mode,
    }