import torch
import random
import numpy as np


class Config:
    DATA_PATH = "data/news.csv"
    CATEGORY_LIST = ["财经", "社会", "教育", "科技", "时政", "体育", "游戏"]
    BART_PATH = "pretrained/bart-base-chinese"
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """设置随机数种子"""
    # 设置 python 随机数种子
    random.seed(seed)
    # 设置 numpy 随机数种子，pandas 也会使用这个种子
    np.random.seed(seed)
    # 设置 torch 随机数种子
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
