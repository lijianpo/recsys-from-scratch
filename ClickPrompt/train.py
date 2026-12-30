"""第 3 步:训练模型。运行:python train.py

    第一阶段 预训练:随机遮住一部分文字,让 BERT 借助 CTR 模型生成的软提示把它们猜出来
    第二阶段 微调:  只训练 CTR 模型预测用户是否喜欢(论文中不带语言模型的微调方式)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import BertTokenizer

from data import BERT_DIR, load_data, text_tokens, to_tensors
from model import ClickPrompt

# 预训练。BERT 在 CPU 上很慢,所以只用 20 万条训练样本
PRETRAIN_SAMPLES = 200000
PRETRAIN_BATCH_SIZE = 256
PRETRAIN_LEARNING_RATE = 0.001
MASK_PROB = 0.15  # 和 BERT 一样,遮住 15% 的词
# 微调。设置和 DCNV2 目录完全相同,方便对比预训练有没有用
EPOCHS = 6
BATCH_SIZE = 2048
LEARNING_RATE = 0.001
MODEL_PATH = "clickprompt.pt"


def mask_tokens(tokens, tokenizer):
    """随机选 15% 的词:其中 80% 换成 [MASK],10% 换成随机的词,10% 保持不变。

    返回新的输入,以及答案(-100 表示这个位置不用猜)。
    """
    mask_id = tokenizer.mask_token_id  # 103。编号不超过 103 的是填充、[CLS]、[SEP] 等特殊标记,不遮
    chosen = (torch.rand(tokens.shape) < MASK_PROB) & (tokens > mask_id)
    luck = torch.rand(tokens.shape)
    inputs = tokens.clone()
    inputs[chosen & (luck < 0.8)] = mask_id
    random_word = chosen & (luck >= 0.8) & (luck < 0.9)
    inputs[random_word] = torch.randint(mask_id + 1, tokenizer.vocab_size, (int(random_word.sum()),))
    targets = tokens.masked_fill(~chosen, -100)
    return inputs, targets


def pretrain(model, x, texts, tokenizer):
    """第一阶段:预训练。CTR 模型、提示生成网络和 BERT 一起训练。"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=PRETRAIN_LEARNING_RATE)
    model.train()
    batches = torch.randperm(len(x))[:PRETRAIN_SAMPLES].split(PRETRAIN_BATCH_SIZE)
    total_loss = 0
    for step, index in enumerate(batches, start=1):
        inputs, targets = mask_tokens(text_tokens(x[index], texts), tokenizer)
        h = model(x[index], inputs)              # [B, 文字长度, hidden_dim]
        chosen = targets != -100                 # 被遮住的位置
        scores = model.mlm_head(h[chosen])       # 对词表中的每个词打分:[被遮住的词数, 词表大小]
        loss = F.cross_entropy(scores, targets[chosen])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if step % 100 == 0:
            print(f"预训练 第 {step}/{len(batches)} 步  损失 {total_loss / 100:.4f}", flush=True)
            total_loss = 0


def evaluate(model, x, y):
    """计算 AUC。AUC 越接近 1 越好,0.5 相当于随机猜。"""
    model.eval()
    with torch.no_grad():
        scores = torch.cat([model(batch) for batch in x.split(BATCH_SIZE)])
    return roc_auc_score(y, scores)


def finetune(model, train_x, train_y, valid_x, valid_y):
    """第二阶段:微调。这里的 model 只是 CTR 模型,训练过程和普通的 CTR 模型一样。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失,内部自带 sigmoid

    best_auc = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        batches = torch.randperm(len(train_y)).split(BATCH_SIZE)  # 打乱样本序号,再分批
        for index in batches:
            loss = loss_fn(model(train_x[index]), train_y[index])
            optimizer.zero_grad()  # 清空旧梯度
            loss.backward()        # 反向传播,计算梯度
            optimizer.step()       # 更新参数
            total_loss += loss.item()

        # 每轮结束后看验证集效果,只保存最好的模型
        auc = evaluate(model, valid_x, valid_y)
        print(f"微调 第 {epoch} 轮  训练损失 {total_loss / len(batches):.4f}  "
              f"验证 AUC {auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), MODEL_PATH)  # 只保存 CTR 模型,预测时不需要 BERT

    print(f"训练完成,最好的模型(验证 AUC {best_auc:.4f})已保存到 {MODEL_PATH}")


def main():
    torch.manual_seed(42)

    train, valid, _, feature_sizes, texts = load_data()
    train_x, train_y = to_tensors(train)
    valid_x, valid_y = to_tensors(valid)
    tokenizer = BertTokenizer.from_pretrained(BERT_DIR)

    model = ClickPrompt(feature_sizes, BERT_DIR)
    pretrain(model, train_x, texts, tokenizer)
    finetune(model.ctr, train_x, train_y, valid_x, valid_y)


if __name__ == "__main__":
    main()
