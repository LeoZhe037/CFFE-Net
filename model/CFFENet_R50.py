import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone.ResNet import Backbone_ResNet50
from module.BaseBlock import BaseConv2d, SpatialAttention, ChannelAttention
from module.Encoder import EGM, CFAM
from module.Decoder import Decoder

from module.mrIM import cmIM


class CFFENet_R50(nn.Module):
    def __init__(self):
        super(CFFENet_R50, self).__init__()
        (
            self.rgb_block1,
            self.rgb_block2,
            self.rgb_block3,
            self.rgb_block4,
            self.rgb_block5,
        ) = Backbone_ResNet50(pretrained=True)

        (
            self.depth_block1,
            self.depth_block2,
            self.depth_block3,
            self.depth_block4,
            self.depth_block5,
        ) = Backbone_ResNet50(pretrained=True)

        res_channels = [64, 256, 512, 1024, 2048]
        channels = [64, 128, 256, 512, 512]

        # layer1
        self.re1_r = BaseConv2d(res_channels[0], channels[0], kernel_size=1)
        self.re1_d = BaseConv2d(res_channels[0], channels[0], kernel_size=1)
        self.conv_rd1 = BaseConv2d(channels[0] * 2, channels[0], kernel_size=1)



        # layer2
        self.re2_r = BaseConv2d(res_channels[1], channels[1], kernel_size=1)
        self.re2_d = BaseConv2d(res_channels[1], channels[1], kernel_size=1)
        self.conv_rd2 = BaseConv2d(channels[1] * 2, channels[1], kernel_size=1)
        self.egm = EGM(channels[0],channels[1])


        # layer3
        self.re3_r = BaseConv2d(res_channels[2], channels[2], kernel_size=1)
        self.re3_d = BaseConv2d(res_channels[2], channels[2], kernel_size=1)

        #self.rgb3 = IGF(channels[1], channels[2], channels[2])
        self.conv1 = BaseConv2d(3 * channels[2], channels[2], kernel_size=1)
        self.sa1 = SpatialAttention(kernel_size=7)

        # layer4
        self.re4_r = BaseConv2d(res_channels[3], channels[3], kernel_size=1)
        self.re4_d = BaseConv2d(res_channels[3], channels[3], kernel_size=1)

        self.cfam2 = CFAM(channels[3])
        #self.rgb4 = IGF(channels[2], channels[3], channels[3])
        self.sa2 = SpatialAttention(kernel_size=7)

        # layer5
        self.re5_r = BaseConv2d(res_channels[4], channels[4], kernel_size=1)
        self.re5_d = BaseConv2d(res_channels[4], channels[4], kernel_size=1)

        self.cfam3 = CFAM(channels[4])

        # # smIM

        self.ca_rgb = ChannelAttention(channels[4])
        self.ca_depth = ChannelAttention(channels[4])
        self.ca_rgbd = ChannelAttention(channels[4])

        self.sa_rgb = SpatialAttention(kernel_size=7)
        self.sa_depth = SpatialAttention(kernel_size=7)
        self.sa_rgbd = SpatialAttention(kernel_size=7)

        # cmIM
        self.cmIM = cmIM(channels[4], squeeze_ratio=1)

        self.conv_rgb = BaseConv2d(channels[4], channels[4], kernel_size=3, padding=1)
        self.conv_depth = BaseConv2d(channels[4], channels[4], kernel_size=3, padding=1)
        self.conv_rgbd = BaseConv2d(channels[4], channels[4], kernel_size=3, padding=1)

        self.decoder = Decoder()

    def forward(self, rgb, depth):
        decoder_rgb_list = []
        decoder_depth_list = []
        decoder_rgbd_list = []

        depth = torch.cat((depth, depth, depth), dim=1)  # 3 352 352

        # encoder layer 1
        conv1_res_r = self.rgb_block1(rgb)
        conv1_res_d = self.depth_block1(depth)
        conv1_r = self.re1_r(conv1_res_r)
        conv1_d = self.re1_d(conv1_res_d)  # torch.Size([3, 64, 176, 176])
        rgbd_1 = self.conv_rd1(torch.cat((conv1_r,conv1_d), dim = 1))

        decoder_rgb_list.append(conv1_r)
        decoder_depth_list.append(conv1_d)
        decoder_rgbd_list.append(rgbd_1) # 64 176 176

        #encoder layer2
        conv2_res_r = self.rgb_block2(conv1_res_r)
        conv2_res_d = self.depth_block2(conv1_res_d)
        conv2_r = self.re2_r(conv2_res_r)
        conv2_d = self.re2_d(conv2_res_d)  # 128 88 88
        rgbd_2 = self.conv_rd2(torch.cat((conv2_r,conv2_d), dim = 1))


        egm = self.egm(conv1_r, conv1_d, conv2_r, conv2_d)
        egm = F.interpolate(egm, size=(44, 44), mode='bilinear', align_corners=True)


        decoder_rgb_list.append(conv2_r)
        decoder_depth_list.append(conv2_d)
        decoder_rgbd_list.append(rgbd_2)

        #
        # encoder layer3
        conv3_res_r = self.rgb_block3(conv2_res_r)
        conv3_res_d = self.depth_block3(conv2_res_d)
        conv3_r = self.re3_r(conv3_res_r)
        conv3_d = self.re3_d(conv3_res_d)  # 256 44 44

        conv3_rgbd = self.conv1(torch.cat((conv3_r,egm,conv3_d),dim = 1))
        conv3_rgbd_map = self.sa1(F.interpolate(conv3_rgbd, scale_factor=1 / 2, mode='bilinear', align_corners=True)) # 1 22 22
        decoder_rgb_list.append(conv3_r)
        decoder_depth_list.append(conv3_d)
        decoder_rgbd_list.append(conv3_rgbd)
        #
        #encoder layer4 512
        conv4_res_r = self.rgb_block4(conv3_res_r)
        conv4_res_d = self.depth_block4(conv3_res_d)
        conv4_r = self.re4_r(conv4_res_r)
        conv4_d = self.re4_d(conv4_res_d)
        #
        conv4_rgbd = self.cfam2(conv4_r, conv4_d)
        conv4_rgbd = conv4_rgbd * conv3_rgbd_map + conv4_rgbd

        conv4_rgbd_down = F.interpolate(conv4_rgbd, scale_factor=1 / 2, mode='bilinear', align_corners=True)
        conv4_rgbd_map = self.sa2(conv4_rgbd_down) # 1 11 11

        decoder_rgb_list.append(conv4_r)
        decoder_depth_list.append(conv4_d)
        decoder_rgbd_list.append(conv4_rgbd)

        # # encoder layer5 1024
        conv5_res_r = self.rgb_block5(conv4_res_r)
        conv5_res_d = self.depth_block5(conv4_res_d)
        conv5_r = self.re5_r(conv5_res_r)
        conv5_d = self.re5_d(conv5_res_d)
        conv5_rgbd = self.cfam3(conv5_r, conv5_d)
        conv5_rgbd = conv5_rgbd * conv4_rgbd_map + conv5_rgbd

        decoder_rgb_list.append(conv5_r)
        decoder_depth_list.append(conv5_d)
        decoder_rgbd_list.append(conv5_rgbd)

        # self-modality attention refinement

        B, C, H, W = conv5_r.size()
        P = H * W

        rgb_SA = self.sa_rgb(conv5_r).view(B, -1, P)  # B * 1 * H * W
        depth_SA = self.sa_depth(conv5_d).view(B, -1, P)
        rgbd_SA = self.sa_rgbd(conv5_rgbd).view(B, -1, P)

        rgb_CA = self.ca_rgb(conv5_r).view(B, C, -1)  # B * C * 1 * 1
        depth_CA = self.ca_depth(conv5_d).view(B, C, -1)
        rgbd_CA = self.ca_rgbd(conv5_rgbd).view(B, C, -1)

        rgb_M = torch.bmm(rgb_CA, rgb_SA).view(B, C, H, W)
        depth_M = torch.bmm(depth_CA, depth_SA).view(B, C, H, W)
        rgbd_M = torch.bmm(rgbd_CA, rgbd_SA).view(B, C, H, W)

        rgb_smIM = conv5_r * rgb_M + conv5_r
        depth_smIM = conv5_d * depth_M + conv5_d
        rgbd_smIM = conv5_rgbd * rgbd_M + conv5_rgbd


        rgb = self.conv_rgb(rgb_smIM)
        depth = self.conv_depth(depth_smIM)
        rgbd = self.conv_rgbd(rgbd_smIM)


        rgb_cmIM, depth_cmIM, rgbd_cmIM = self.cmIM(rgb, depth, rgbd) #1024

        decoder_rgb_list.append(rgb_cmIM)
        decoder_depth_list.append(depth_cmIM)
        decoder_rgbd_list.append(rgbd_cmIM)

        #
        # # decoder
        #rgb_map, depth_map, rgbd_map = self.decoder(decoder_rgb_list, decoder_depth_list, rgbd_cmIM)
        rgb_map, depth_map, rgbd_map = self.decoder(decoder_rgb_list, decoder_depth_list, decoder_rgbd_list)
        return rgb_map, depth_map, rgbd_map

if __name__ == '__main__':
    rgb = torch.randn(3,3,352,352)
    depth = torch.randn(3,1,352, 352)
    model = CFFENet_R50()
    model(rgb,depth)