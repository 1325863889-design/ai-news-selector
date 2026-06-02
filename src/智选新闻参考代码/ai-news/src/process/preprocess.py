from collections import defaultdict
from transformers import AutoTokenizer, DataCollatorForSeq2Seq
from datasets import load_dataset, ClassLabel
import sys
from pathlib import Path
src_path = Path(__file__).parent.parent
sys.path.append(str(src_path))
from configuration import config
import logging
logging.basicConfig(encoding="utf-8",
                    level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",  # 日志格式（包含时间）
                    datefmt="%Y-%m-%d %H:%M:%S"  # 日期时间格式
                    )
logger = logging.getLogger(__file__)


def process_data():
    all_dataset = load_dataset('csv',data_files=[str(config.DATA_PATH / 'raw' / 'news.csv')])
    tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_PATH / 'bart-base-chinese')
    category_label = ClassLabel(names=["财经", "社会", "教育", "科技", "时政", "体育", "游戏"])
    def _map_fn(batch,task_type):
        tokenized_batch = tokenizer(
            batch["text"],
            truncation=True,
            max_length=config.MAX_INPUT_LENGTH,  # 建议显式设置
            # padding="max_length",  # 或 "longest"，但训练时通常用 "max_length"
        )
        if task_type == "category":
            labels = [category_label.str2int(category) for category in batch["category"]]
            return {
                "input_ids":tokenized_batch["input_ids"],
                "labels": labels
            }
        elif task_type == "summarize":

            # tokenized_labels = tokenizer(
            #     batch["summary"],
            #     truncation = True,
            #     max_length = config.MAX_INPUT_LENGTH,
            #     # padding="max_length",  # 保持 batch 内长度一致
            # )
            # labels = [
            #     [(label if label != tokenizer.pad_token_id else -100) for label in label_seq]
            #     for label_seq in tokenized_labels["input_ids"]
            # ]
            # return {
            # "input_ids":tokenized_batch["input_ids"],
            # "attention_mask":tokenized_batch["attention_mask"],
            # "labels" : labels
            # }
            # 过滤掉 summary 为空的样本
            valid_indices = [i for i, s in enumerate(batch["summary"]) if s and isinstance(s, str) and s.strip()]
            if not valid_indices:
                return {}  # 跳过这个 batch

            texts = [batch["text"][i] for i in valid_indices]
            summaries = [batch["summary"][i] for i in valid_indices]

            model_inputs = tokenizer(
                texts,
                truncation=True,
                max_length=config.MAX_INPUT_LENGTH,
            )

            # with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                    summaries,
                    truncation=True,
                    max_length=config.MAX_INPUT_LENGTH,
                )



            model_inputs["labels"] = labels["input_ids"]
            return model_inputs

    category_dataset = all_dataset.map(_map_fn,batched=True,remove_columns=["category","text","summary"],fn_kwargs={"task_type":"category"})
    summary_dataset = all_dataset.map(_map_fn,batched=True,remove_columns=["category","text","summary"],fn_kwargs={"task_type":"summarize"})

    category_data = category_dataset['train'].train_test_split(test_size=config.TEST_DATA_RATIO)
    category_train_val = category_data["train"].train_test_split(train_size=0.8 / 0.9 )
    category_data["train"], category_data["valid"] =category_train_val["train"],category_train_val["test"]
    category_data.save_to_disk(config.DATA_PATH / 'processed' / 'category')

    summary_data = summary_dataset['train'].train_test_split(test_size=config.TEST_DATA_RATIO)
    summary_train_val = summary_data["train"].train_test_split(train_size=0.8 / 0.9)
    summary_data["train"], summary_data["valid"] = summary_train_val["train"], summary_train_val["test"]
    summary_data.save_to_disk(config.DATA_PATH / 'processed' / 'summary')

def get_dataloader(split="train",tokenizer=None,task_type=None,select_num=None,batch_size=None):
    """
    加载
    :param split 需要加载的数据分片
    :return:
    """
    from torch.utils.data import DataLoader
    from datasets import load_from_disk
    from transformers import DataCollatorWithPadding,DataCollatorForTokenClassification
    data_path = str(config.DATA_PATH / 'processed' / task_type / split  )
    if select_num:
        dataset = load_from_disk(dataset_path=data_path).select(range(select_num))
    else:
        dataset = load_from_disk(dataset_path=data_path)

    # data_collator = DataCollatorWithPadding(tokenizer,padding=True,return_tensors='pt') # 使用这个没有对label进行pad，导致无法构建torch张量
    if task_type == "category":
        data_collator = DataCollatorWithPadding(tokenizer,padding=True,return_tensors='pt')
    elif task_type == "summary":
        # 这里会对label进行填充，填充完成后，在进行forward时，需要判断哪里填充了-100，然后使用pad_token_id来进行填充构造
        data_collator = DataCollatorForSeq2Seq(tokenizer,padding=True,return_tensors='pt')
    else:
        raise ValueError("task type WRONG")
    # data_collator = DataCollatorForTokenClassification(tokenizer,padding=True,return_tensors='pt')
    data_loader = DataLoader(dataset,batch_size=config.BATCH_SIZE if not batch_size else batch_size,shuffle=True,collate_fn=data_collator)
    return data_loader


def test_get_data():
    data_loader = get_dataloader(split="valid",
        tokenizer=AutoTokenizer.from_pretrained(str(config.PRETRAINED_PATH / 'bart-base-chinese')),task_type="category")
    # print(len(data_loader))
    for data in data_loader:
        print(data)

if __name__ == '__main__':
    test_get_data()



