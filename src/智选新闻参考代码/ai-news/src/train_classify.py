# 两种方式，一种是使用原生API来进行训练，不自己单写
from transformers.trainer import Trainer,TrainingArguments,EvalPrediction
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, BartForSequenceClassification, \
    DataCollatorWithPadding
from transformers import BartForConditionalGeneration,AutoTokenizer,DataCollatorForSeq2Seq,EarlyStoppingCallback
import sys
from pathlib import Path
file_path = Path(__file__).parent
sys.path.append(str(file_path))
from configuration import config
from datasets import load_from_disk
from evaluate import load
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
tokenizer = AutoTokenizer.from_pretrained(config.PRETRAINED_PATH / 'bart-base-chinese')
def remove_padding_2d(labels, pad_token_id=-100):
    """返回一个列表，每个元素是该样本去掉 padding 后的一维数组"""
    cleaned = []
    for row in labels:
        cleaned.append(row[row != pad_token_id])
    return cleaned
def eval_metrics(eval_prediction:EvalPrediction)->dict:
    """
    验证集评估模型好坏指标

    :return:
    """
    logits, labels = eval_prediction.predictions[0],eval_prediction.label_ids
    preds = np.argmax(logits, axis=-1)
    mask = labels != -100
    # 通过布尔索引，可以自动将结果铺平为一维数组，
    y_true = labels[mask]
    y_pred = preds[mask]
    acc = (y_true == y_pred).mean()  # 计算准确率，正确样本数  / 总样本数
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    outputs_result = {
        "accuracy": float(acc),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
    }
    print(outputs_result)
    return outputs_result




def train():
    CATEGORY_LIST = ["财经", "社会", "教育", "科技", "时政", "体育", "游戏"]
    model = BartForSequenceClassification.from_pretrained(config.PRETRAINED_PATH / 'bart-base-chinese',num_labels=len(CATEGORY_LIST))
    train_dataset = load_from_disk(config.DATA_PATH / 'processed' / 'category' / 'train')
    eval_dataset = load_from_disk(config.DATA_PATH / 'processed' / 'category' / 'valid').select(range(500))
    data_collator = DataCollatorWithPadding(tokenizer)
    training_arguments = TrainingArguments(
        # resume_from_checkpoint=str(config.FINETUNED_PATH / 'checkpoint-17500'),
        output_dir=str(config.FINETUNED_PATH / 'category'),
        overwrite_output_dir= True,
        do_train=True,
        do_eval=True,
        eval_accumulation_steps=20,
        eval_strategy="steps",
        eval_steps=300, #
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        num_train_epochs=config.NUM_EPOCHES,
        metric_for_best_model="eval_f1",
        lr_scheduler_type="linear",
        warmup_ratio=0.1,
        save_strategy="steps",
        save_steps=200,
        fp16=True,
        greater_is_better=True,
    )
    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=eval_metrics,
        data_collator=data_collator
    )
    trainer.train()
    final_eval_metrics = trainer.evaluate()
    print(final_eval_metrics)
    # 获取当前最佳模型的f1分数
    best_metric = getattr(trainer.state, "best_metric", 0.0)
    best_dir = config.FINETUNED_PATH / 'category' / "best"
    # 如果最终验证的f1分数高于之前的最佳分数，则保存为最佳模型
    if final_eval_metrics.get("eval_f1", 0.0) >= best_metric:
        trainer.save_model(best_dir)
        tokenizer.save_pretrained(best_dir)
    # 如果最终模型不是最佳的，则将最佳检查点保存为 best
    else:
        import os
        import shutil
        best_checkpoint = trainer.state.best_model_checkpoint
        if best_checkpoint:
            if os.path.exists(best_dir):
                shutil.rmtree(best_dir)
            shutil.copytree(best_checkpoint, best_dir, dirs_exist_ok=True)
            tokenizer.save_pretrained(best_dir)

if __name__ == '__main__':
    train()