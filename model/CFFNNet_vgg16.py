import torch
import torch.nn as nn
import torch.nn.functional as F

from backbone.vgg import VGG16
from module.mrIM import cmIM
from module.BaseBlock import BaseConv2d, SpatialAttention, ChannelAttention
from module.Decoder import Decoder
from module.Encoder import EGM, CFAM, RDE, DSE


class CFFENet_V16(nn.Module):
    """
    The implementation of "CIR-Net: Cross-Modality Interaction and Refinement for RGB-D Salient Object Detection"
    """
    def __init__(self, backbone='vgg16', norm_layer=nn.BatchNorm2d):
        super(CFFENet_V16, self).__init__()
        # @ vgg16
        self.vgg_r = VGG16()
        self.vgg_d = VGG16()

        channels = [64, 128, 256, 512, 512]
        self.depth_refine1 = RDE(channels[0])  # layer1 a 64 128 256
        self.depth_refine2 = RDE(channels[1])


        # layer 3
        self.rgb_refine1 = DSE(channels[2])
        self.cfam1 = CFAM(channels[2])
        self.conv1 = BaseConv2d(3 * channels[2], channels[2], kernel_size=1)
        self.sa1 = SpatialAttention(kernel_size=7)

        # layer 4
        self.rgb_refine2 = DSE(channels[3])
        self.cfam2 = CFAM(channels[3])
        self.conv2 = BaseConv2d(2 * channels[3], channels[3], kernel_size=1)
        self.sa2 = SpatialAttention(kernel_size=7)

        # layer 5
        self.rgb_refine3 = DSE(channels[4])
        self.cfam3 = CFAM(channels[4])
        self.conv3 = BaseConv2d(2 * channels[4], channels[4], kernel_size=1)

        self.ca_rgb = ChannelAttention(channels[4])
        self.ca_depth = ChannelAttention(channels[4])
        self.ca_rgbd = ChannelAttention(channels[4])

        self.sa_rgb = SpatialAttention(kernel_size=7)
        self.sa_depth = SpatialAttention(kernel_size=7)
        self.sa_rgbd = SpatialAttention(kernel_size=7)

        # cross-modality weighting refinement
        self.cmWR = cmIM(channels[4], squeeze_ratio=1)

        self.conv_rgb = BaseConv2d(channels[4], channels[4], kernel_size = 3, padding=1)
        self.conv_depth = BaseConv2d(channels[4], channels[4], kernel_size = 3, padding=1)
        self.conv_rgbd = BaseConv2d(channels[4], channels[4], kernel_size = 3, padding=1)

        self.decoder = Decoder()


    def forward(self, rgb, depth):
        decoder_rgb_list = []
        decoder_depth_list = []
        depth = torch.cat((depth, depth, depth), dim=1)

        # encoder layer 1
        conv1_r = self.vgg_r.conv1(rgb)
        conv1_d = self.vgg_d.conv1(depth)
        conv1_d = self.depth_refine1(conv1_r,conv1_d)
        decoder_rgb_list.append(conv1_r)
        decoder_depth_list.append(conv1_d)
        # encoder layer 2
        conv2_r = self.vgg_r.conv2(conv1_r)
        conv2_d = self.vgg_d.conv2(conv1_d)
        conv2_d = self.depth_refine1(conv2_r, conv2_d)
        decoder_rgb_list.append(conv2_r)
        decoder_depth_list.append(conv2_d)


        # encoder layer 3
        conv3_r = self.vgg_r.conv3(conv2_r)
        conv3_d = self.vgg_d.conv3(conv2_d)
        conv3_r = self.rgb_refine1(conv3_r,conv3_d)
        conv3_rgbd = self.cfam1(conv3_r,conv3_d)
        conv3_rgbd = F.interpolate(conv3_rgbd, scale_factor=1 / 2, mode='bilinear', align_corners=True)

        conv3_rgbd_map = self.sa1(conv3_rgbd)
        decoder_rgb_list.append(conv3_r)
        decoder_depth_list.append(conv3_d)

        # encoder layer 4
        conv4_r = self.vgg_r.conv4_1(conv3_r)
        conv4_d = self.vgg_d.conv4_1(conv3_d)
        conv4_r = self.rgb_refine2(conv4_r, conv4_d)
        conv4_rgbd = self.cfam2(conv4_r, conv4_d)

        conv4_rgbd = conv4_rgbd * conv3_rgbd_map + conv4_rgbd
        conv4_rgbd = F.interpolate(conv4_rgbd, scale_factor=1/2, mode='bilinear', align_corners=True)
        conv4_rgbd_map = self.sa2(conv4_rgbd)
        decoder_rgb_list.append(conv4_r)
        decoder_depth_list.append(conv4_d)

        # encoder layer 5
        conv5_r = self.vgg_r.conv5_1(conv4_r)
        conv5_d = self.vgg_d.conv5_1(conv4_d)
        conv5_r = self.rgb_refine3(conv5_r, conv5_d)
        conv5_rgbd = self.cfam3(conv5_r, conv5_d)
        # progressive attention guided integration unit
        conv5_rgbd = conv5_rgbd * conv4_rgbd_map + conv5_rgbd
        decoder_rgb_list.append(conv5_r)
        decoder_depth_list.append(conv5_d)

        # self-modality attention refinement
        # B, C, H, W = conv5_r.size()
        # P = H * W
        #
        # rgb_SA = self.sa_rgb(conv5_r).view(B, -1, P)            # B * 1 * H * W
        # depth_SA = self.sa_depth(conv5_d).view(B, -1, P)
        # rgbd_SA = self.sa_rgbd(conv5_rgbd).view(B, -1, P)
        #
        # rgb_CA = self.ca_rgb(conv5_r).view(B, C, -1)           # B * C * 1 * 1
        # depth_CA = self.ca_depth(conv5_d).view(B, C, -1)
        # rgbd_CA = self.ca_rgbd(conv5_rgbd).view(B, C, -1)
        #
        # rgb_M = torch.bmm(rgb_CA, rgb_SA).view(B, C, H, W)
        # depth_M = torch.bmm(depth_CA, depth_SA).view(B, C, H, W)
        # rgbd_M = torch.bmm(rgbd_CA, rgbd_SA).view(B, C, H, W)
        #
        # rgb_smAR = conv5_r *  rgb_M + conv5_r
        # depth_smAR = conv5_d * depth_M + conv5_d
        # rgbd_smAR = conv5_rgbd * rgbd_M + conv5_rgbd

        #

        rgb = self.conv_rgb(conv5_r)
        depth = self.conv_depth(conv5_d)
        rgbd = self.conv_rgbd(conv5_rgbd)

        # cross-modality weighting refinement
        rgb_cmWR, depth_cmWR, rgbd_cmWR = self.cmWR(rgb, depth, rgbd)
        
        decoder_rgb_list.append(rgb_cmWR)
        decoder_depth_list.append(depth_cmWR)
        
        # decoder
        rgb_map, depth_map, rgbd_map = self.decoder(decoder_rgb_list, decoder_depth_list, rgbd_cmWR)


        return rgb_map, depth_map, rgbd_map
