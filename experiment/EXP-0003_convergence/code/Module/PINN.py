# import numpy as np
# coding = utf-8
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
# from torch.utils.data import DataLoader
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# import matplotlib.pyplot as plt
# import pandas as pd
from collections import OrderedDict

class _Sin(nn.Module):
    def forward(self, x):
        return torch.sin(x)

class _ReLU2(nn.Module):
    def forward(self, x):
        return F.relu(x) ** 2

class Net(torch.nn.Module):
    def __init__(self, layers):
        super(Net, self).__init__()
        # parameters
        self.depth = len(layers) - 1

        # set up layer order dict
        act_name = os.environ.get('PSINN_ACTIVATION', 'tanh').strip().lower()
        if act_name == 'tanh':
            self.activation = torch.nn.Tanh
        elif act_name == 'sin':
            self.activation = _Sin
        elif act_name == 'relu2':
            self.activation = _ReLU2
        else:
            raise ValueError(f'Unknown PSINN_ACTIVATION={act_name}')

        layer_list = list()
        for i in range(self.depth - 1):
            layer_list.append(
                ('layer_%d' % i, torch.nn.Linear(layers[i], layers[i + 1]))
            )
            layer_list.append(('activation_%d' % i, self.activation()))

        layer_list.append(
            ('layer_%d' % (self.depth - 1), torch.nn.Linear(layers[-2], layers[-1]))
        )
        layerDict = OrderedDict(layer_list)

        # deploy layers
        self.layers = torch.nn.Sequential(layerDict)
        self.iter = 0
        self.iter_list = []
        self.loss_list = []
        self.loss_f_list = []
        self.loss_d_list = []
        self.loss_b_list = []
        self.loss_teach_list = []
        self.loss_rgl_list = []
        self.para_ud_list = []

    def forward(self, x):
        out = self.layers(x)
        return out
    
