import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from module.BaseBlock import SpatialAttention,ChannelAttention,BaseConv2d

class EGM(nn.Module):

    def __init__(self, in_planes1, in_planes2):
        super(EGM, self).__init__()
        self.conv1 = BaseConv2d(in_planes1,in_planes1 * 2, kernel_size= 1)
        self.conv2 = BaseConv2d(in_planes1 * 2, in_planes1 * 4, kernel_size= 3)
        self.conv3 = BaseConv2d(in_planes2,in_planes2 * 2, kernel_size=1)
        self.conv4 = BaseConv2d(in_planes2 * 2, in_planes2 * 2, kernel_size= 3)

    def forward(self,rgb1,depth1,rgb2,depth2):
        rgb1 = self.conv2(self.conv1(rgb1))
        rgb2 = F.interpolate(rgb2, scale_factor= 2, mode="bilinear",align_corners=True )
        rgb2 = self.conv4(self.conv3(rgb2))
        rgb = rgb1 * rgb2

        depth1 = self.conv2(self.conv1(depth1))
        depth2 = F.interpolate(depth2, scale_factor=2, mode="bilinear", align_corners=True)
        depth2 = self.conv4(self.conv3(depth2))
        depth = depth1 * depth2

        return  rgb * depth

class RDE(nn.Module):
    """
    The implementation of RGB-induced details enhancement module.
    """

    def __init__(self, channel: int) -> None:
        super(RDE, self).__init__()
        self.conv_pool = nn.Sequential(
            nn.Conv2d(channel * 2, channel, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel, channel, kernel_size=3, padding=1)
        )

        self.conv1 = nn.Conv2d(1, 1, kernel_size=7, padding=3, bias=False)
        self.conv2 = nn.Conv2d(1, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, input_rgb: Tensor, input_depth: Tensor) -> Tensor:
        rgbd = torch.cat([input_rgb, input_depth], dim=1)
        feature_pool = self.conv_pool(rgbd)

        x, _ = torch.max(input_depth, dim=1, keepdim=True)
        x = self.conv2(self.conv1(x))
        mask = torch.sigmoid(x)

        depth_enhance = feature_pool * mask + input_depth

        return depth_enhance


class DSE(nn.Module):
    """
    The implementation of depth-induced semantic enhancement module.
    """

    def __init__(self, channel: int, ratio: int = 4) -> None:
        super(DSE, self).__init__()
        self.sa1 = SpatialAttention(kernel_size=3)
        self.sa2 = SpatialAttention(kernel_size=3)

        self.ca1 = ChannelAttention(channel, ratio)
        self.ca2 = ChannelAttention(channel, ratio)

    def forward(self, input_rgb, input_depth):
        # attention level
        map_depth = self.sa1(input_depth)
        input_rgb_sa = input_rgb.mul(map_depth) + input_rgb # torch.Size([16, 64, 176, 176])
        map_depth2 = self.sa2(input_depth)
        input_depth_sa = input_depth.mul(map_depth2) + input_depth
        input_depth_sa_ca = self.ca2(input_depth_sa)

        return input_rgb_sa.mul(input_depth_sa_ca)


class CFAM(nn.Module):
    def __init__(self, channel:int):
        super(CFAM, self).__init__()
        self.conv1 = nn.Conv2d(1,channel, kernel_size=1)
        self.conv2 = BaseConv2d(channel * 2, channel, kernel_size= 1)

    def forward(self, rgb, depth):
        B, C, H, W = rgb.size()  # 16 512 22 22
        P = H * W  # 484
        # rgb branch
        rgb1 = rgb.view(B, -1, P).permute(0, 2, 1)  # 16 484 512
        depth1 = depth.view(B, -1, P)  # 16 512 484
        rgb_matrix = torch.sigmoid(torch.bmm(rgb1, depth1)) # 16 484 484
        rgb_max,_ = torch.max(rgb_matrix, dim=1, keepdim=True)
        rgb_mean = torch.mean(rgb_matrix, dim=1, keepdim=True)
        mean_max_weight = torch.mul(rgb_max, rgb_mean).view(B, -1, H, W)
        rgb_brach = F.softmax(self.conv1(mean_max_weight), dim=-1)


        #depth branch
        rgbd_mix = torch.mul(rgb,depth)  # 16  512 22 22    #rgbd torch.Size([16, 512, 22, 22])
        rgbdcat = torch.cat((rgb, depth), dim=1)  # 16 512*2 22 22
        depth_branch = self.conv2(rgbdcat)  # 16 512 22 22
        depth_branch = torch.mul(rgbd_mix,depth_branch)
        return torch.matmul(rgb_brach, depth_branch)




if __name__ == '__main__':
    rgb = torch.randn(16 ,512 ,22 ,22)
    depth = torch.randn(16 ,512 ,22 ,22)
    res = CFAM(512)
    res2 = res(rgb,depth)
    print(res2.size())








