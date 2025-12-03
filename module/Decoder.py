import torch
import torch.nn as nn
import torch.nn.functional as F
from module.BaseBlock import BaseConv2d, ChannelAttention,SpatialAttention


class RorD_Decoder(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(RorD_Decoder, self).__init__()
        self.conv1 = BaseConv2d(in_channels * 2, out_channels, kernel_size=3, padding=1)
        self.conv2 = BaseConv2d(out_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, fea_before, fea_vgg):
        """
        Args:
            fea_before: previous decoder feature
            fea_vgg: previous encoder feature
        Returns:
            fea_out: the fused decoder feature
        """
        fea_mix = self.conv1(torch.cat((fea_before, fea_vgg), dim=1))
        fea_out = self.conv2(fea_mix)

        return fea_out

class Decoder(nn.Module):
    def __init__(self):
        super(Decoder, self).__init__()
        channels = [64, 128, 256, 512, 512]

        self.r1 = RorD_Decoder(channels[4], channels[3])
        self.r2 = RorD_Decoder(channels[3], channels[2])
        self.r3 = RorD_Decoder(channels[2], channels[1])
        self.r4 = RorD_Decoder(channels[1], channels[0])
        self.r5 = RorD_Decoder(channels[0], 3)

        self.d1 = RorD_Decoder(channels[4], channels[3])
        self.d2 = RorD_Decoder(channels[3], channels[2])
        self.d3 = RorD_Decoder(channels[2], channels[1])
        self.d4 = RorD_Decoder(channels[1], channels[0])
        self.d5 = RorD_Decoder(channels[0], 3)

        #
        self.rd1 = RorD_Decoder(channels[4], channels[3])
        self.rd2 = RorD_Decoder(channels[3], channels[2])
        self.rd3 = RorD_Decoder(channels[2], channels[1])
        self.rd4 = RorD_Decoder(channels[1], channels[0])
        self.rd5 = RorD_Decoder(channels[0], 3)





        self.conv_r_map = nn.Conv2d(3, 1, kernel_size=3, padding=1)
        self.conv_d_map = nn.Conv2d(3, 1, kernel_size=3, padding=1)
        self.conv_rgbd_map = nn.Conv2d(3, 1, kernel_size=3, padding=1)

        self.stage2 = IAM(channels[2], channels[1], channels[0], 4)




    def forward(self, rgb_list, depth_list, rgbd_list):
        """
        Args:
            rgb_list: the list of rgb encoder features
            depth_list: the list of depth encoder features
            rgbd: the refine rgbd feature by cmWR unit

        Returns:
            the saliency map of rgb, depth, rgbd stream

        """
        # decoder stream rgb
        rgb_block5 = self.r1(rgb_list[5], rgb_list[4])  # [B, 512, 16, 16]
        rgb_block5_up = F.interpolate(rgb_block5, scale_factor=2, mode='bilinear')
        rgb_block4 = self.r2(rgb_block5_up, rgb_list[3])  # [B, 256, 22, 22]
        rgb_block4_up = F.interpolate(rgb_block4, scale_factor=2, mode='bilinear')
        rgb_block3 = self.r3(rgb_block4_up, rgb_list[2])  # [B, 128, 44, 44]
        rgb_block3_up = F.interpolate(rgb_block3, scale_factor=2, mode='bilinear')
        rgb_block5_refine, rgb_block4_refine, rgb_block3_refine = self.stage1(rgb_block5_up, rgb_block4_up,
                                                                                 rgb_block3_up)
        rgb_block2 = self.r4(rgb_block3_up, rgb_list[1])  # [B, 64, 64, 64]
        rgb_block2_up = F.interpolate(rgb_block2, scale_factor=2, mode='bilinear')
        rgb_block4_refine, rgb_block3_refine, rgb_block2_refine = self.stage2(rgb_block4_refine, rgb_block3_refine,
                                                                                 rgb_block2_up)
        rgb_block1 = self.r5(rgb_block2_refine, rgb_list[0])  # [B, 3, 64, 64]
        rgb_block1_up = F.interpolate(rgb_block1, scale_factor=2, mode='bilinear')

        # decoder stream depth
        depth_block5 = self.d1(depth_list[5], depth_list[4])
        depth_block5_up = F.interpolate(depth_block5, scale_factor=2, mode='bilinear')
        depth_block4 = self.d2(depth_block5_up, depth_list[3])
        depth_block4_up = F.interpolate(depth_block4, scale_factor=2, mode='bilinear')
        depth_block3 = self.d3(depth_block4_up, depth_list[2])
        depth_block3_up = F.interpolate(depth_block3, scale_factor=2, mode='bilinear')

        depth_block5_refine, depth_block4_refine, depth_block3_refine = self.stage1(depth_block5_up, depth_block4_up,
                                                                              depth_block3_up)

        depth_block2 = self.d4(depth_block3_up, depth_list[1])
        depth_block2_up = F.interpolate(depth_block2, scale_factor=2, mode='bilinear')
        depth_block4_refine, depth_block3_refine, depth_block2_refine = self.stage2(depth_block4_refine, depth_block3_refine,
                                                                                 depth_block2_up)

        depth_block1 = self.d5(depth_block2_refine, depth_list[0])
        depth_block1_up = F.interpolate(depth_block1, scale_factor=2, mode='bilinear')

        # decoder stream rgbd
        rgbd_block5 = self.rd1(rgbd_list[5], rgbd_list[4])
        rgbd_block5_up = F.interpolate(rgbd_block5, scale_factor=2, mode='bilinear')
        rgbd_block4 = self.rd2(rgbd_block5_up, rgbd_list[3])
        rgbd_block4_up = F.interpolate(rgbd_block4, scale_factor=2, mode='bilinear')
        rgbd_block3 = self.rd3(rgbd_block4_up, rgbd_list[2])
        rgbd_block3_up = F.interpolate(rgbd_block3, scale_factor=2, mode='bilinear')
        rgbd_block5_refine, rgbd_block4_refine, rgbd_block3_refine = self.stage1(rgbd_block5_up, rgbd_block4_up,
                                                                                 rgbd_block3_up)
        rgbd_block2 = self.rd4(rgbd_block3_up, rgbd_list[1])
        rgbd_block2_up = F.interpolate(rgbd_block2, scale_factor=2, mode='bilinear')
        rgbd_block4_refine, rgbd_block3_refine, rgbd_block2_refine = self.stage2(rgbd_block4_refine, rgbd_block3_refine,rgbd_block2_up)

        rgbd_block1 = self.rd5(rgbd_block2_refine, rgbd_list[0])
        rgbd_block1_up = F.interpolate(rgbd_block1, scale_factor=2, mode='bilinear')




        rgb_map = self.conv_d_map(rgb_block1_up)
        depth_map = self.conv_d_map(depth_block1_up)
        rgbd_map = self.conv_d_map(rgbd_block1_up)


        return rgb_map,depth_map,rgbd_map

class IAM(nn.Module):
    def __init__(self, channels_low, channels_middle, channels_high, branches):
        super(IAM, self).__init__()
        self.refine = SelfRefine(channels_middle)
        self.low_before = nn.Sequential(
            nn.Conv2d(channels_low, channels_middle, 3, 2, 1, bias=False),
            norm_layer(channels_middle),
            nn.ReLU(inplace=True)
        )
        self.high_before = nn.Sequential(
            nn.Conv2d(channels_high, channels_middle, 3, 1, 1, bias=False),
            norm_layer(channels_middle),
            nn.ReLU(inplace=True)
        )


        self.high_after = nn.Sequential(
            nn.Conv2d(channels_middle, channels_high, 3, 2, 1, bias=False),
            norm_layer(channels_high),
            nn.ReLU(inplace=True)
        )
        self.middle_after = nn.Sequential(
            nn.Conv2d(channels_middle, channels_middle, 3, 1, 1, bias=False),
            norm_layer(channels_middle),
            nn.ReLU(inplace=True)
        )
        self.low_after = nn.Sequential(
            nn.Conv2d(channels_middle, channels_low, 3, 1, 1, bias=False),
            norm_layer(channels_low),
            nn.ReLU(inplace=True)
        )

    def forward(self, low, middle, high):
        high_tmp = F.interpolate(high, middle.shape[2:], mode='bilinear', align_corners=True)
        high_tmp = self.high_before(high_tmp)
        middle_tmp = middle
        low_tmp = F.interpolate(self.low_before(low), middle.shape[2:], mode='bilinear', align_corners=True)
        #256 44 44
        fuse_tmp = torch.cat([high_tmp, middle_tmp, low_tmp], dim=1) #768 44 44
        fuse = self.refine(fuse_tmp)


        high = high + F.interpolate(self.high_after(fuse), high.shape[2:], mode='bilinear', align_corners=True)
        middle = middle + self.middle_after(fuse)
        low = low + self.low_after(F.interpolate(fuse, low.shape[2:], mode='bilinear', align_corners=True))
        return low, middle, high


class SelfRefine(nn.Module):
    def __init__(self, channel): #channel 256
        super(SelfRefine, self).__init__()
        channels = channel * 3
        self.att = SelfAttention(channels)
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channel, 3, 1, 1, bias=False),
            norm_layer(channel),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.conv(self.att(x)))

class SelfAttention(nn.Module):
    def __init__(self, channel, ratio = 4):
        super(SelfAttention, self).__init__()
        ratio = ratio
        self.conv_query = nn.Conv2d(channel, channel // ratio, 1, bias=False)
        self.conv_key = nn.Conv2d(channel, channel // ratio, 1, bias=False)
        self.conv_value = nn.Conv2d(channel, channel, 1, bias=False)

    def forward(self, x):
        n, c, h, w = x.shape
        feature_q = self.conv_query(x).view(n, -1, h * w).permute(0, 2, 1)
        feature_k = self.conv_key(x).view(n, -1, h * w)
        mask = torch.bmm(feature_q, feature_k)
        mask = torch.softmax(mask, dim=-1)
        feature_v = self.conv_value(x).view(n, c, -1)
        feat = torch.bmm(feature_v, mask.permute(0, 2, 1))
        feat = feat.view(n, c, h, w)
        return feat

def norm_layer(channel, norm_name='gn'):
    if norm_name == 'bn':
        return nn.BatchNorm2d(channel)
    elif norm_name == 'gn':
        return nn.GroupNorm(min(32, channel // 4), channel)

class MS(nn.Module): #256 44 44
    def __init__(self, channels, branches):
        super(MS, self).__init__()

        convs = []
        convs.append(nn.Sequential(
            nn.Conv2d(channels * 3, channels, 3, 2, 1, bias=False),
            norm_layer(channels)
        ))
        for branch in range(2, branches):
            convs.append(nn.Sequential(
                nn.Conv2d(channels, channels, 3, 2, 1, bias=False),
                norm_layer(channels)
            ))
        if branches != 1:
            convs.append(nn.Sequential(
                nn.Conv2d(channels, channels, 3, 1, 1, dilation=2, bias=False),
                norm_layer(channels)
            ))

        convs2 = []
        for i in range(1, branches):
            convs2.append(nn.Sequential(
                nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
                norm_layer(channels)
            ))
        self.convs = nn.ModuleList(convs)
        self.convs2 = nn.ModuleList(convs2)
        self.final = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            norm_layer(channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        res = []
        target_shape = x.shape[2:]
        for i in range(len(self.convs)):
            x = self.convs[i](x)
            res.append(x)

        for i in range(len(res) - 1, 0, -1):
            res[i] = F.interpolate(res[i], res[i - 1].shape[2:], mode='bilinear', align_corners=True)
            res[i - 1] = res[i] + res[i - 1]
            res[i - 1] = self.convs2[i - 1](res[i - 1])
        return self.final(F.interpolate(res[0], target_shape, mode='bilinear', align_corners=True))



if __name__ == '__main__':
    decoder = IAM(channels=1024,branches=4)
    low = torch.randn(3,1024,11,11)
    middle = torch.randn(3,1024,22,22)
    high = torch.randn(3,1024,44,44)
    low, middle , high =  decoder(low,middle,high)
    print(low.size())
    print(middle.size())
    print(high.size())


