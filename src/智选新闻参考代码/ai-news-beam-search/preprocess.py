import torch
import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence


def process(
    task,
    data_path,
    max_examples,
    batch_size,
    tokenizer,
    train_ratio=0.8,
    test_ratio=0.1,
    category_list=None,
):
    """
    数据预处理

    参数:
    - task: 任务类型，["classify","summarize"]
    - data_path: 数据路径
    - train_ratio: 训练集比例
    - test_ratio: 测试集比例
    - max_examples: 最大样本数
    - batch_size: 批次大小
    - tokenizer: 分词器
    - category_list: 分类类别列表

    返回值:
    - dataloader: 数据加载器
    """

    def _map_fn(batch):
        fn = {
            "input_ids": tokenizer(batch["text"], max_length=1024, truncation=True)[
                "input_ids"
            ]
        }
        if task == "summarize":
            fn["summary"] = tokenizer(
                batch["summary"], max_length=128, truncation=True
            )["input_ids"]
        elif task == "classify":
            fn["category"] = [category_map[cat] for cat in batch["category"]]
        return fn

    def _collate_fn(batch):
        input_ids = [torch.tensor(x["input_ids"]) for x in batch]
        input_ids = pad_sequence(input_ids, True, tokenizer.pad_token_id)
        attention_mask = (input_ids != tokenizer.pad_token_id).int()
        if task == "summarize":
            labels = [torch.tensor(x["summary"]) for x in batch]
            labels = pad_sequence(labels, True, -100)
        elif task == "classify":
            labels = torch.tensor([x["category"] for x in batch])
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    if task == "classify":
        # 如果是分类任务，检查是否提供分类类别列表
        assert category_list is not None, "缺少分类类别列表参数"
        # 从数据中读取文本和分类类别
        columns = ["text", "category"]
        # 定义分类类别到数字的映射
        category_map = {cat: i for i, cat in enumerate(category_list)}
    elif task == "summarize":
        # 从数据中读取文本和摘要
        columns = ["text", "summary"]
    else:
        raise ValueError("任务类型须为 classify 或 summarize")

    # 读取数据，随机采样
    df = pd.read_csv(data_path)[columns].dropna()
    df = df.sample(min(len(df), max_examples))
    dataset = Dataset.from_pandas(df)

    # tokenize 处理，分出训练集、验证集、测试集
    dataset = dataset.map(_map_fn, batched=True)
    train_size = int(dataset.num_rows * train_ratio)
    dataset = dataset.train_test_split(test_size=test_ratio)
    dataset["train"], dataset["valid"] = (
        dataset["train"].train_test_split(train_size=train_size).values()
    )
    # 转换为DataLoader
    return {
        phase: DataLoader(
            dataset=dataset[phase],
            batch_size=batch_size,
            collate_fn=_collate_fn,
            shuffle=(phase == "train"),
        )
        for phase in ["train", "test", "valid"]
    }


if __name__ == "__main__":
    from common import Config
    from transformers import AutoTokenizer

    dataloader = process(
        task="summarize",
        data_path=Config.DATA_PATH,
        train_ratio=Config.TRAIN_RATIO,
        test_ratio=Config.TEST_RATIO,
        max_examples=200,
        batch_size=Config.BATCH_SIZE,
        tokenizer=AutoTokenizer.from_pretrained(Config.BART_PATH),
        category_list=Config.CATEGORY_LIST,
    )
    print(next(iter(dataloader["train"])))
