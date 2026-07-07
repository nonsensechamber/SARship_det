#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import os

import torch.nn as nn

from yolox.exp import Exp as MyExp
from yolox.data import ValTransform


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.depth = 0.33
        self.width = 0.25
        self.input_size = (416, 416)
        #self.mosaic_scale = (0.5, 1.5)
        self.random_size = (10, 20)
        self.test_size = (416, 416)
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.enable_mixup = False
        self.mosaic_prob = 0.9
        # Dataset path — set SSDD_DATA_DIR env var or edit here
        self.data_dir = os.environ.get("SSDD_DATA_DIR", "datasets/SSDD")
        self.train_ann = "train.json"
        self.val_ann = "test_offshore.json"
        self.test_ann = "test.json"
        
        # 添加较小的学习率配置
        #self.basic_lr_per_img = 0.001 / 64.0  # 减小学习率，用于继续训练
        #self.scheduler = "cos"  # 使用余弦退火调度器
        # 设置训练轮数
        self.max_epoch = 300

        self.nmsthre = 0.65  # 调整NMS阈值，默认是0.5或0.45
        self.test_conf = 0.01  # 可以同时调整测试置信度阈值

        self.save_history_ckpt = False  # 保存历史检查点

        self.num_classes = 1

        # 设置损失函数
        #self.iou_loss = "ciou"

    def get_dataset(self, cache=False, cache_type="ram"):
        from yolox.data import COCODataset, TrainTransform
        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.train_ann,
            name="images", 
            img_size=self.input_size,
            preproc=TrainTransform(
                max_labels=50,
                flip_prob=self.flip_prob,
                hsv_prob=self.hsv_prob),
            cache=cache,
            cache_type=cache_type,
        )
    
    def get_train_dataset(self, **kwargs):
        dataset = self.get_dataset(cache=False, cache_type="ram")
        return dataset

    def get_eval_dataset(self, **kwargs):
        from yolox.data import COCODataset
        return COCODataset(
            data_dir=self.data_dir,
            json_file=self.val_ann,
            name="images",
            img_size=self.test_size,
            preproc=ValTransform(legacy=False),
        )

    def get_model(self, sublinear=False):

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 1e-3
                    m.momentum = 0.03
        if "model" not in self.__dict__:
            from yolox.models import YOLOX, YOLOPAFPN, YOLOXHead
            in_channels = [256, 512, 1024]
            # NANO model use depthwise = True, which is main difference.
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=in_channels, depthwise=True)
            head = YOLOXHead(self.num_classes, self.width, in_channels=in_channels, depthwise=True)
            self.model = YOLOX(backbone, head)

        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        return self.model
