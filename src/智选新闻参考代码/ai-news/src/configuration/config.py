
# 路径参数
from pathlib import Path
ROOT_PATH = Path(__file__).parent.parent.parent

DATA_PATH = ROOT_PATH / 'data'
PRETRAINED_PATH = ROOT_PATH / 'pretrained'
FINETUNED_PATH = ROOT_PATH / 'finetuned'
CHECKPOINT_PATH = ROOT_PATH / 'finetuned'
# 数据处理参数
MAX_INPUT_LENGTH = 1024


# 训练参数
NUM_EPOCHES = 3
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
TEST_DATA_RATIO = 0.1
WEIGHT_DECAY = 1e-4