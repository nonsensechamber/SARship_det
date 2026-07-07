#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.
import os

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.depth = 0.33
        self.width = 0.50
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]

        self.input_size = (512, 512)
        self.test_size = (512, 512)

        # Dataset path — set SSDD_DATA_DIR env var or edit here
        self.data_dir = os.environ.get("SSDD_DATA_DIR", "datasets/SSDD")
        self.train_ann = "train.json"
        self.val_ann = "test_offshore.json"
        self.test_ann = "test_inshore.json"
        self.max_epoch = 20
        self.num_classes = 1
        self.data_num_workers = 4
        self.eval_interval = 1

