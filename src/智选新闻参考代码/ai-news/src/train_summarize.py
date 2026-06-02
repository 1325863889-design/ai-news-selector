# 两种方式，一种是使用原生API来进行训练，不自己单写
from transformers.trainer import Trainer,TrainingArguments,EvalPrediction
from transformers import Seq2SeqTrainer,Seq2SeqTrainingArguments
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
    import jieba
    predictions = eval_prediction.predictions
    labels = eval_prediction.label_ids
    clean_labels = remove_padding_2d(labels)
    predictions = remove_padding_2d(predictions)
    decoded_labels = tokenizer.batch_decode(clean_labels, skip_special_tokens=True)
    decoded_labels = [sentence.replace(" ","") for sentence in decoded_labels]
    decoded_preds = tokenizer.batch_decode(predictions,skip_special_tokens=True)
    decoded_preds = [pred_sentence.replace(" ","") for pred_sentence in decoded_preds]
    result = load("rouge").compute(
        predictions=decoded_preds,
        references=decoded_labels,
        tokenizer = jieba.lcut
    )
    print(result)
    return {k: round(v * 100, 4) for k, v in result.items()}




def train():
    data_collator = DataCollatorForSeq2Seq(tokenizer, padding=True, return_tensors='pt')
    model = BartForConditionalGeneration.from_pretrained(config.CHECKPOINT_PATH / 'checkpoint-14000')
    train_dataset = load_from_disk(config.DATA_PATH / 'processed' / 'summary' / 'train')
    eval_dataset = load_from_disk(config.DATA_PATH / 'processed' / 'summary' / 'valid').select(range(800))
    training_arguments = Seq2SeqTrainingArguments(
        resume_from_checkpoint=str(config.FINETUNED_PATH / 'checkpoint-14000'),
        output_dir=str(config.FINETUNED_PATH),
        overwrite_output_dir= True,
        do_train=True,
        do_eval=True,
        eval_accumulation_steps=20,
        eval_strategy="steps",
        eval_steps=300, # 1000步评估一次，和下面的save_strategy所对应，当前会按照rouge1的分数来评估是否需要保存
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.BATCH_SIZE,
        learning_rate=config.LEARNING_RATE,
        num_train_epochs=config.NUM_EPOCHES,
        metric_for_best_model="eval_rouge1",
        lr_scheduler_type="linear",
        warmup_ratio=0.1,
        save_strategy="steps",
        save_steps=500,
        fp16=True,
        greater_is_better=True,
        predict_with_generate = True,

    )
    # training_arguments.predict_with_generate = True
    # training_arguments.generation_config = None
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_arguments,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=eval_metrics,
        data_collator=data_collator
        # compute_loss_func=loss_compute
    )
    trainer.train(resume_from_checkpoint=True)
    final_eval_metrics = trainer.evaluate()
    print(final_eval_metrics)
    # 获取当前最佳模型的f1分数
    best_metric = getattr(trainer.state, "best_metric", 0.0)
    best_dir = config.FINETUNED_PATH / "best"
    # 如果最终验证的f1分数高于之前的最佳分数，则保存为最佳模型
    if final_eval_metrics.get("eval_rougeL", 0.0) >= best_metric:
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