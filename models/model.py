import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torch.nn import init
import math

class Identity(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x

class FoFNet_VGG16(nn.Module):
    def __init__(self):
        super(FoFNet_VGG16, self).__init__()
        #vgg16
        net1 = models.vgg16(pretrained=False)
        net2 = models.vgg16(pretrained=False)
        pth_path='./models/pretrained_models/vgg16-397923af.pth'
        pretrained_dict=torch.load(pth_path)
        net1.load_state_dict(pretrained_dict)
        net2.load_state_dict(pretrained_dict)
        self.fine_net = net1.features[:-1]
        self.coarse_net = net2.features[:-1]
        
        self.conv = nn.Sequential(
            nn.Conv2d(1024, 1, 1),
            nn.Sigmoid()
        )
        for param in self.conv.modules():
            if isinstance(param, nn.Conv2d):
                init.xavier_uniform_(param.weight)
                if param.bias:
                    init.constant_(param.bias, 0)
    def forward(self, input_fine):
        input_coarse = F.interpolate(input_fine, scale_factor=(0.5, 0.5))
        fine_feature = self.fine_net(input_fine)
        coarse_feature = self.coarse_net(input_coarse)
        coarse_feature = F.interpolate(coarse_feature, scale_factor=(2, 2), mode='bilinear')
        feature = torch.cat((fine_feature, coarse_feature), dim=1)
        self.featuremap = feature.detach()
        pred_fix = self.conv(feature)
        return pred_fix

class FoFNet(nn.Module):
    def __init__(self):
        super(FoFNet, self).__init__()
        # #vgg16
        # net1 = models.vgg16(pretrained=False)
        # net2 = models.vgg16(pretrained=False)
        # pth_path='./models/pretrained_models/vgg16-397923af.pth'
        # pretrained_dict=torch.load(pth_path)
        # net1.load_state_dict(pretrained_dict)
        # net2.load_state_dict(pretrained_dict)
        # self.fine_net = net1.features[:-1]
        # self.coarse_net = net2.features[:-1]

        #resnet34
        net1 = models.resnet34(pretrained=False)
        net2 = models.resnet34(pretrained=False)
        pth_path='./models/pretrained_models/resnet34-333f7ec4.pth'
        pretrained_dict=torch.load(pth_path)
        net1.load_state_dict(pretrained_dict)
        net2.load_state_dict(pretrained_dict)
        net1.fc = Identity()
        net1.avgpool = Identity()
        net2.fc = Identity()
        net2.avgpool = Identity()
        self.fine_net = net1
        self.coarse_net = net2
        
        self.conv = nn.Sequential(
            nn.Conv2d(1024, 1, 1),
            nn.Sigmoid()
        )
        for param in self.conv.parameters():
            if isinstance(param, nn.Conv2d):
                init.xavier_uniform(param.weight)
                if param.bias:
                    init.constant(param.bias, 0)
    def forward(self, input_fine):
        input_coarse = F.interpolate(input_fine, scale_factor=(0.5, 0.5))
        fine_feature = self.fine_net(input_fine)
        fine_feature = fine_feature.reshape([fine_feature.size(0), fine_feature.size(1)//(math.ceil(input_fine.size(2)/32)*math.ceil(input_fine.size(3)/32)), math.ceil(input_fine.size(2)/32), math.ceil(input_fine.size(3)/32)])
        coarse_feature = self.coarse_net(input_coarse)
        coarse_feature = coarse_feature.reshape([coarse_feature.size(0), coarse_feature.size(1)//(math.ceil(input_coarse.size(2)/32)*math.ceil(input_coarse.size(3)/32)), math.ceil(input_coarse.size(2)/32), math.ceil(input_coarse.size(3)/32)])
        coarse_feature = F.interpolate(coarse_feature, size=(fine_feature.size(2), fine_feature.size(3)), mode='bilinear')
        feature = torch.cat((fine_feature, coarse_feature), dim=1)
        self.featuremap = feature.detach()
        pred_fix = self.conv(feature)
        return pred_fix

class DeepSVDDNet(nn.Module):
    def __init__(self, in_channel, hidden_channel, out_channel):
        super(DeepSVDDNet, self).__init__()
        self.classifer = nn.Sequential(
            nn.Linear(in_channel, hidden_channel, bias=False),
            nn.LeakyReLU(),
            nn.Linear(hidden_channel, out_channel, bias=False)
        )
        for param in self.parameters():
            if isinstance(param, nn.Linear):
                init.xavier_uniform(param.weight)
    def forward(self, input):      
        return self.classifer(F.leaky_relu(input))
        