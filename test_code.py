# import torch

# print("GPU 사용 가능 여부:", torch.cuda.is_available())
# if torch.cuda.is_available():
#     print("GPU 이름:", torch.cuda.get_device_name(0))
#     print("GPU 개수:", torch.cuda.device_count())
#     print("현재 사용 중인 디바이스:", torch.cuda.current_device())


# import torchvision
# print(torchvision.__file__)

import torch
import torchvision

print("torch version:", torch.__version__)
print("torchvision version:", torchvision.__version__)
print("torch.library.register_fake:", hasattr(torch.library, "register_fake"))
