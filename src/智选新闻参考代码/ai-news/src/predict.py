import torch
from transformers import BartForConditionalGeneration,AutoTokenizer
from configuration import config
from evaluate import load
from tqdm import tqdm
model = BartForConditionalGeneration.from_pretrained(config.CHECKPOINT_PATH / 'checkpoint-36000')
tokenizer = AutoTokenizer.from_pretrained(config.CHECKPOINT_PATH / 'checkpoint-36000')
device = 'cuda'

def remove_padding_2d(labels, pad_token_id=-100):
    """返回一个列表，每个元素是该样本去掉 padding 后的一维数组"""
    cleaned = []
    for row in labels:
        cleaned.append(row[row != pad_token_id])
    return cleaned

def eval_metrics(labels,predictions)->dict:
    """
    验证集评估模型好坏指标

    :return:
    """
    import jieba
    labels = remove_padding_2d(labels)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    decoded_labels = [sentence.replace(" ","") for sentence in decoded_labels]
    decoded_preds = tokenizer.batch_decode(predictions,skip_special_tokens=True)
    decoded_preds = [pred_sentence.replace(" ","") for pred_sentence in decoded_preds]
    result = load("rouge").compute(
        predictions=decoded_preds,
        references=decoded_labels,
        tokenizer = jieba.lcut
    )
    print(result)
    with open("evaluate_data.txt",encoding="utf-8",mode="w") as file:
        for label ,pred in zip(decoded_labels,decoded_preds):
            file.write("新闻:\n--------------------\n")
            file.write(pred)
            file.write("\n\n")
            file.write("摘要：\n--------------------\n")
            file.write(label)
            file.write("\n\n")
    return {k: round(v * 100, 4) for k, v in result.items()}

def test_dataset_evaluate():
    from process.preprocess import get_dataloader
    data_loader = get_dataloader(split="test",tokenizer=tokenizer,task_type="summary",batch_size=32)
    all_preds = []
    all_labels = []
    model.to(device)
    model.eval()
    for data in tqdm(data_loader,desc="验证"):
        with torch.no_grad():
            input_ids = data["input_ids"].to(device)
            attention_mask = data["attention_mask"].to(device)
            res = model.generate(input_ids=input_ids,attention_mask=data["attention_mask"].to(device)).cpu().numpy()
            all_preds.extend(res)
            all_labels.extend(data["labels"].numpy())
    value = eval_metrics(labels=all_labels,predictions=all_preds)
    print(value)





def few_example_predict():
    text = [
        "4月13日，全球首个人形机器人半程马拉松赛将在北京亦庄举行。赛事由北京市体育局、北京市经济和信息化局、中央广播电视总台北京总站、北京经济技术开发区管理委员会等单位联合主办。随着比赛临近，参赛机器人在跑道上进行了首次路测。路测期间，机器人们表现如何？",
        "据日本鹿儿岛地方气象台消息，当地时间3日13时49分左右，位于鹿儿岛县和宫崎县交界地区雾岛山的新燃岳火山喷发，火山灰柱最大高度达5000米。",
        "自7月7日开始，在中国人民抗日战争纪念馆举办“为了民族解放与世界和平——纪念中国人民抗日战争暨世界反法西斯战争胜利80周年主题展览”，展出照片1525张、文物3237件。主题展览将作为基本陈列长期展出。",
        "近日，印度中央邦博帕尔市一座铁路立交桥引发全球关注。这座桥的致命缺陷并非偷工减料或结构坍塌，而是惊现90 度直角转弯，司机必须紧急刹车才能通过，被网友调侃为 “现实版神庙逃亡赛道”。更讽刺的是，这座桥至今尚未通车，却已因设计失误导致 7 名工程师停职、两家建筑公司被列入黑名单。",
    ]

    result = tokenizer(text, return_tensors='pt', padding=True, truncation=True,
                       max_length=model.config.max_position_embeddings)
    res = model.generate(result["input_ids"])
    final_res = tokenizer.batch_decode(res, skip_special_tokens=True)
    print(final_res)

if __name__ == '__main__':
    test_dataset_evaluate()

"""
checkpoint-36000 结果：测试集数据量大小为1000
{'rouge1': np.float64(0.3867591040446778), 'rouge2': np.float64(0.1961730482753668), 'rougeL': np.float64(0.368311912248275), 'rougeLsum': np.float64(0.36837036725297245)}
{'rouge1': np.float64(38.6759), 'rouge2': np.float64(19.6173), 'rougeL': np.float64(36.8312), 'rougeLsum': np.float64(36.837)}
"""