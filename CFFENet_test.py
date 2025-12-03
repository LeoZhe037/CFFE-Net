import os
import cv2
import time
import numpy as np

import torch
import torch.nn.functional as F

from PIL import Image
from settings.options import opt
from settings.dataLoader import test_dataset
from  model.CFFENet_R50 import CFFENet_R50
from  model.CFFNNet_vgg16 import CFFENet_V16

os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id

# load the model
print('load model...')
if opt.backbone == 'R50':
    model = CFFENet_R50()
else:
    model = CFFENet_V16()
print('Use backbone' + opt.backbone)
gpu_num = torch.cuda.device_count()
# load gpu
if gpu_num == 1:
    print("Use Single GPU-", opt.gpu_id)
elif gpu_num > 1:
    print("Use multiple GPUs-", opt.gpu_id)
    model = torch.nn.DataParallel(model)

model.load_state_dict(torch.load('CFFENet_cpts/' + opt.test_model, map_location='cpu'))


model.cuda()
model.eval()

test_datasets = ['SIP', 'DUT', 'NJU2K', 'STERE', 'NLPR', 'LFSD']

dataset_path = opt.test_path

for dataset in test_datasets:
    print("Testing {} ...".format(dataset))
    save_path = 'test_maps/' + dataset + '/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    image_root = dataset_path + dataset + '/RGB/'
    depth_root = dataset_path + dataset + '/depth/'
    gt_root = dataset_path + dataset + '/GT/'
    test_loader = test_dataset(image_root, depth_root, gt_root, opt.testsize)
    mae_sum = 0
    for i in range(test_loader.size):
        image_s, depth_s, gt_s, name = test_loader.load_data()
        name = name.split('/')[-1]
        gt = np.asarray(gt_s, np.float32)
        gt /= (gt.max() + 1e-8)
        image = image_s.cuda()
        depth = depth_s.cuda()
        _, _, res = model(image, depth)
        res =  F.upsample(res, size=gt.shape, mode='bilinear', align_corners=False)
        res = res.sigmoid().data.cpu().numpy().squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])  # 新加
        print('save img to: ', save_path + name)
        cv2.imwrite(save_path + name, res*255)
    mae = mae_sum / test_loader.size
    print("MAE", mae)
    print("Dataset:{} testing completed.".format(dataset))
print("Test Done!")