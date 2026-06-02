from datetime import datetime
from preprocess import process
from common import Config, set_seed
from train import ClassifyTrainer, SummarizeTrainer
from torch.utils.tensorboard.writer import SummaryWriter
from models_def import ClassifyModel, CustomSummarizeModel

set_seed(42)
max_examples = 100000
batch_size = 8
epochs = 2
learning_rate = 5e-5
device = Config.DEVICE
model_name = Config.BART_PATH
category_list = Config.CATEGORY_LIST
data_path = Config.DATA_PATH


def model_go(task, train=None, test=None, inference=None, model_params_path=None):
    assert task in ["classify", "summarize"], "任务类型必须为 classify 或 summarize"
    match task:
        case "classify":
            model = ClassifyModel(model_name, category_list)
            trainer = ClassifyTrainer(model, device, epochs, learning_rate)
        case "summarize":
            model = CustomSummarizeModel(model_name)
            trainer = SummarizeTrainer(model, device, epochs, learning_rate)
    if train or test:
        dataloader = process(
            task,
            data_path,
            max_examples,
            batch_size,
            model.tokenizer,
            category_list=category_list,
        )

    writer = None
    this_id = datetime.now().strftime("%Y%m%d%H%M%S")
    model.load_params(model_params_path)

    if train:
        writer = SummaryWriter(f"logs/{task}-{this_id}")
        model_params_path = f"finetuned/{task}-{this_id}.pt"
        trainer(dataloader, model_params_path, writer)

    if test:
        trainer(dataloader, writer=writer, is_test=True)

    if writer:
        writer.close()

    if inference:
        return model.predict(text, device)


text = [
    "4月13日，全球首个人形机器人半程马拉松赛将在北京亦庄举行。赛事由北京市体育局、北京市经济和信息化局、中央广播电视总台北京总站、北京经济技术开发区管理委员会等单位联合主办。随着比赛临近，参赛机器人在跑道上进行了首次路测。路测期间，机器人们表现如何？",
    "据日本鹿儿岛地方气象台消息，当地时间3日13时49分左右，位于鹿儿岛县和宫崎县交界地区雾岛山的新燃岳火山喷发，火山灰柱最大高度达5000米。",
    "自7月7日开始，在中国人民抗日战争纪念馆举办“为了民族解放与世界和平——纪念中国人民抗日战争暨世界反法西斯战争胜利80周年主题展览”，展出照片1525张、文物3237件。主题展览将作为基本陈列长期展出。",
    "近日，印度中央邦博帕尔市一座铁路立交桥引发全球关注。这座桥的致命缺陷并非偷工减料或结构坍塌，而是惊现90 度直角转弯，司机必须紧急刹车才能通过，被网友调侃为 “现实版神庙逃亡赛道”。更讽刺的是，这座桥至今尚未通车，却已因设计失误导致 7 名工程师停职、两家建筑公司被列入黑名单。",
]

category = model_go("classify", 1, 1, 1, "finetuned/classify.pt")
summary = model_go("summarize", 1, 1, 1, "finetuned/summarize.pt")

for t, c, s in zip(text, category, summary):
    print(f"文本：{t}\n类别：{c}\n摘要：{s}\n")
