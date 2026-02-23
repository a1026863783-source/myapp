import torch
ckpt = torch.load('dipai_cnn.pth', map_location='cpu')
print('keys:', sorted(list(ckpt.keys())))
classes = ckpt.get('classes')
print('classes:', classes)
print('norm_size:', ckpt.get('norm_size'))
print('epochs:', ckpt.get('epochs'))
print('train_size:', ckpt.get('train_size'))
print('class_map:', ckpt.get('map'))
