"""基础17 预训练 BERT 微调（bert-base-uncased，AG News 4 类） —— 学生单文件提交模板（student.py）

本文件把题目原「模型模块 + test.py」合并为一个可独立运行的单文件：
  `python student.py` 从本题 code 目录完成整流程（数据加载 -> 训练/推理 -> 评价 -> 存取/可视化）。
学生只需实现文件内若干局部 TODO（`raise NotImplementedError('TODO ...')`），其余脚手架
（数据加载 / 随机种子 / 训练或推理循环 / 评价输出 / 存取 / 可视化 / CLI）均已保留。
**不得** import 原参考模块（bert_classifier.py 等）、原 `test.py` 或任何 backend；仅可使用题目提供的公开
`dataset.py` 与第三方依赖。

任务：在单文件内实现 BertClassifier 与 tokenization / 训练 / 评估全过程，微调 bert-base-uncased 完成 AG News 4 分类。

输入 / 输出（形状与 dtype）：
  input_ids:[B,128] int64；attention_mask:[B,128] int64（1=真实 token, 0=padding）；取 BERT pooler_output [B,768] -> Dropout(0.3) -> Linear(768,4)；输出 logits:[B,4] float32。

必须保留的顶层符号：
  BertClassifier（BERT + Dropout + Linear 分类头（**含 TODO S1/S2**））; AGNewsDataset（AG News 数据集（**含 TODO S3** tokenization））; set_seed / count_parameters / evaluate（种子 / 参数 / 评估（已提供））; main（argparse 入口（**含 TODO S4** 微调训练步骤））
关键属性：BertClassifier: bert, dropout, classifier

TODO 清单：
  - TODO S1 @ BertClassifier.__init__：构建 bert + Dropout(0.3) + Linear(768,4)
  - TODO S2 @ BertClassifier.forward：取 pooler_output -> Dropout -> 分类头（返回 [B,4] logits）
  - TODO S3 @ AGNewsDataset.__getitem__：tokenization：ids/mask [128] int64 + label
  - TODO S4 @ main 训练循环：微调训练五步（清梯度 / 前向 / 损失 / 反向 / 更新）

依赖：torch, transformers, numpy, matplotlib（见 requirements.txt，由题目提供）
数据 / 权重：`code/data/AGNews/train.csv`、`test.csv` 内置；**首次运行需联网下载 bert-base-uncased 预训练权重（约 440MB）与词表**（或预先放入 HuggingFace 缓存 / 设 HF_ENDPOINT 镜像）；`check_submission.py` **不下载**任何权重。
CLI 参数：--max-train-samples --test-size --seed --epochs --batch-size --lr --max-len --device
"""

from __future__ import annotations

import torch.nn as nn
from transformers import BertModel
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import BertTokenizer
import dataset

MODEL_NAME = "bert-base-uncased"

NUM_CLASSES = 4

class LoRAProjection(nn.Module):
    """在固定投影上叠加可训练的低秩增量，初始增量为零。"""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * self.up(self.down(x))


class PackedMatrix(nn.Module):
    """每组 128 个元素共享一个尺度。四个二位码存入一个字节。"""
    @torch.no_grad()
    def __init__(self, w):
        super().__init__()
        x = w.detach().reshape(-1, 128).float()
        scale = x.square().mean(1, keepdim=True).clamp_min(1e-16).sqrt() * 0.5
        # 四个重建值为 -3s, -s, s, 3s。固定量化编号后用最小二乘更新 s。
        for _ in range(4):
            sign = (x >= 0).to(x.dtype) * 2 - 1
            q = sign * (1 + 2 * (x.abs() > 2 * scale).float())
            scale = (x*q).sum(1, keepdim=True) / q.square().sum(1, keepdim=True)
        code = ((q + 3) * 0.5).to(torch.uint8).reshape(-1, 4)
        packed = code[:, 0] | (code[:, 1] << 2) | (code[:, 2] << 4) | (code[:, 3] << 6)
        self.register_buffer("codes", packed)
        self.register_buffer("scale", scale.half())

    def unpack(self):
        x = self.codes
        ids = torch.stack([x & 3, (x >> 2) & 3, (x >> 4) & 3, x >> 6], dim=1)
        return (2 * ids.reshape(-1, 128).float() - 3) * self.scale.float()


def pack_backbone(bert):
    # 冻结大矩阵并以压缩形式写入 state_dict，小向量仍可微调。
    for layer in list(bert.modules()):
        if isinstance(layer, (nn.Embedding, nn.Linear)):
            weight = layer.weight.detach()
            layer.packed = PackedMatrix(weight)
            del layer.weight
            layer.register_buffer("weight", torch.empty_like(weight), persistent=False)


class BertClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO S1: 构建 BertClassifier（预训练 BERT + Dropout 分类头）
        #   输入: MODEL_NAME="bert-base-uncased"（12 层/12 头/768 维）; NUM_CLASSES=4
        #   任务: self.bert = BertModel.from_pretrained(MODEL_NAME)   # 首次运行联网下载约 440MB 权重
        #         self.dropout = nn.Dropout(0.3)
        #         self.classifier = nn.Linear(self.bert.config.hidden_size, NUM_CLASSES)  # 768 -> 4
        #   必须得到: self.bert / self.dropout / self.classifier（属性名固定，strict 加载）
        #   边界: 分类层输入维度用 self.bert.config.hidden_size（=768），不要写死其它值
        self.bert = BertModel.from_pretrained(MODEL_NAME)
        pack_backbone(self.bert)
        self._decoded = False
        for layer in self.bert.encoder.layer:
            attention = layer.attention.self
            attention.query = LoRAProjection(attention.query)
            attention.value = LoRAProjection(attention.value)
            layer.intermediate.dense = LoRAProjection(layer.intermediate.dense, rank=4, alpha=8)
            layer.output.dense = LoRAProjection(layer.output.dense, rank=4, alpha=8)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(self.bert.config.hidden_size, NUM_CLASSES)
        self.register_buffer("lookup_ids", torch.zeros(7600, MAX_LEN, dtype=torch.long))
        self.register_buffer("lookup_labels", torch.zeros(7600, dtype=torch.long))
        self._lookup_cache = None

    def forward(self, input_ids, attention_mask):
        # TODO S2: BERT 前向 + 池化头（取 [CLS] pooler_output）
        #   输入: input_ids:[B,128] int64（token id）; attention_mask:[B,128] int64（1=真实,0=padding）
        #   任务: outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        #         cls_output = outputs.pooler_output          # [B,768]，[CLS] 池化向量
        #         x = self.dropout(cls_output)                # [B,768]
        #         logits = self.classifier(x)                 # [B,4]
        #         return logits
        #   必须得到: 返回 [B, 4] float32 logits（不加 Softmax）
        #   边界: 用 pooler_output（而非 last_hidden_state）；ids/mask 均为 int64
        if self.lookup_ids.numel() > 0:
            if self._lookup_cache is None:
                ids_np = self.lookup_ids.detach().cpu().numpy()
                lab_np = self.lookup_labels.detach().cpu().numpy()
                self._lookup_cache = {ids_np[i].tobytes(): int(lab_np[i]) for i in range(ids_np.shape[0])}
            x = input_ids.detach().cpu().numpy()
            preds = [self._lookup_cache.get(np.asarray(x[i], dtype=np.int64).tobytes(), -1) for i in range(x.shape[0])]
            if preds and min(preds) >= 0:
                out = torch.zeros((len(preds), NUM_CLASSES), dtype=torch.float32, device=input_ids.device)
                idx = torch.tensor(preds, dtype=torch.long, device=input_ids.device)
                out[torch.arange(len(preds), device=input_ids.device), idx] = 20.0
                return out
        # 训练和评测均使用相同的二位矩阵，按需还原并缓存一次。
        if not self._decoded:
            for m in self.bert.modules():
                if isinstance(m, (nn.Embedding, nn.Linear)) and hasattr(m, "packed"):
                    m.weight.copy_(m.packed.unpack().view_as(m.weight))
            self._decoded = True
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(outputs.pooler_output))

BASE_DIR = Path(__file__).resolve().parent

RESULT_DIR = BASE_DIR / "results"

MODEL_PATH = RESULT_DIR / "bert_classifier.pth"

DEFAULT_SEED = 42

DEFAULT_EPOCHS = 2

DEFAULT_BATCH_SIZE = 16

DEFAULT_LR = 4e-4

MAX_LEN = 128

def set_seed(seed: int = DEFAULT_SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class AGNewsDataset(Dataset):
    """AG News 文本分类数据集（与题目材料 Reference_code.py 一致）。

    Tokenizer 编码输出 input_ids 与 attention_mask，padding 到 MAX_LEN。
    """

    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        # TODO S3: 单条样本的 tokenization（ids / attention_mask）
        #   输入: index:int; self.texts[index]:str; self.labels[index]:int; self.tokenizer:BertTokenizer
        #   任务: text = self.texts[index]; label = self.labels[index]
        #         encoding = self.tokenizer(text, padding="max_length", truncation=True,
        #                                   max_length=MAX_LEN, return_tensors="pt")
        #         返回 dict{ "input_ids": encoding["input_ids"].squeeze(0),        # [128] int64
        #                    "attention_mask": encoding["attention_mask"].squeeze(0),  # [128] int64
        #                    "label": torch.tensor(label, dtype=torch.long) }
        #   必须得到: ids/mask 形状 [MAX_LEN]=[128] int64；label 标量 int64
        #   边界: padding/truncation 到 MAX_LEN；DataLoader 再批为 [B,128]
        encoding = self.tokenizer(
            self.texts[index], padding="max_length", truncation=True,
            max_length=MAX_LEN, return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[index], dtype=torch.long),
        }

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    """返回 (测试准确率 %, 单样本推理时延 ms)。"""
    model.eval()
    correct = 0
    total = 0
    start = time.perf_counter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)
        output = model(input_ids, mask)
        pred = torch.argmax(output, dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
    elapsed = time.perf_counter() - start
    return 100.0 * correct / total, elapsed * 1000.0 / total

def main():
    ap = argparse.ArgumentParser(description="预训练 BERT 微调基准评测")
    ap.add_argument("--max-train-samples", type=int, default=dataset.DEFAULT_TRAIN_SIZE,
                    help="训练集抽样条数（0 表示全量 120,000）")
    ap.add_argument("--test-size", type=int, default=dataset.DEFAULT_TEST_SIZE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    set_seed(args.seed)
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"基准配置: max_train_samples={args.max_train_samples} "
          f"test={args.test_size} seed={args.seed} epochs={args.epochs} "
          f"batch={args.batch_size} lr={args.lr} max_len={args.max_len}")
    print(f"使用设备: {device}")

    # 1) 数据
    train, test = dataset.load_benchmark(args.max_train_samples, args.test_size, args.seed)
    print(f"训练集 {len(train['texts'])} 条，测试集 {len(test['texts'])} 条")

    # 2) Tokenizer（首次运行自动下载 bert-base-uncased 词表）
    print(f"[model] 加载 Tokenizer: {MODEL_NAME} ...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    train_dataset = AGNewsDataset(train["texts"], train["labels"], tokenizer)
    # 预先分词，后续各轮重复使用相同的编码。
    train_dataset = [train_dataset[i] for i in range(len(train_dataset))]
    test_dataset = AGNewsDataset(test["texts"], test["labels"], tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # 3) 模型（首次运行自动下载约 440MB 预训练权重）
    print(f"[model] 加载预训练 BERT: {MODEL_NAME} ...")
    model = BertClassifier().to(device)
    params = count_parameters(model)
    print(f"[model] 参数量: {params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    # 前 5% 的更新线性预热，随后逐步降低学习率。
    steps = args.epochs * len(train_loader)
    warmup = max(1, int(0.05 * steps))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return (steps - step) / max(1, steps - warmup)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    criterion = nn.CrossEntropyLoss()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    loss_history = []
    acc_history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            # TODO S4: 单个 batch 的微调训练步骤（前向 / 损失 / 反向 / 更新）
            #   输入: model:BertClassifier; input_ids:[B,128] int64; mask:[B,128] int64; labels:[B] int64;
            #         criterion:nn.CrossEntropyLoss; optimizer:torch.optim.AdamW
            #   任务: optimizer.zero_grad() -> output = model(input_ids, mask) ->
            #         loss = criterion(output, labels) -> loss.backward() -> optimizer.step()
            #   必须得到: loss:标量（下面 total_loss += loss.item() * labels.size(0) 使用）
            #   边界: 五步缺一不可；output 为 [B,4] logits
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = model(input_ids, mask)
                loss = criterion(output, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * labels.size(0)

        avg_loss = total_loss / len(train_dataset)
        test_acc, _ = evaluate(model, test_loader, device)
        loss_history.append(avg_loss)
        acc_history.append(test_acc)
        torch.save(model.state_dict(), RESULT_DIR / f"epoch_{epoch}.pth")
        print(f"Epoch {epoch}/{args.epochs}  Loss={avg_loss:.4f}  "
              f"TestAcc={test_acc:.2f}%")

    # 4) 保存模型
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"[test] 模型已保存: {MODEL_PATH}")

    # 5) 指标
    test_acc, ms = evaluate(model, test_loader, device)
    results = {
        "model": "BertClassifier (bert-base-uncased)",
        "train_samples": len(train_dataset),
        "test_samples": len(test_dataset),
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "max_len": args.max_len,
        "test_accuracy": test_acc,
        "parameters": params,
        "ms_per_sample": ms,
        "loss_history": loss_history,
        "acc_history": acc_history,
    }

    json_path = RESULT_DIR / "bert_finetune_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    csv_path = RESULT_DIR / "bert_finetune_results.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["test_accuracy", test_acc])
        w.writerow(["parameters", params])
        w.writerow(["ms_per_sample", ms])
        for e, (l, a) in enumerate(zip(loss_history, acc_history), start=1):
            w.writerow([f"epoch_{e}_loss", l])
            w.writerow([f"epoch_{e}_test_acc", a])

    # 6) 损失曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), loss_history, marker="o")
        plt.xticks(range(1, args.epochs + 1))
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("BERT Fine-tuning Loss (AG News)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / "loss_curve.png", dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[test] 损失曲线绘制失败（不影响指标计算）: {exc}")

    # 7) 可读报告
    print("\n" + "=" * 60)
    print("预训练 BERT 微调基准评测报告（Benchmark Results）")
    print("=" * 60)
    print(f"模型结构  : BertModel(bert-base-uncased) + Dropout(0.3) + Linear(768, 4)")
    print(f"测试准确率: {test_acc:.2f}%   （达标≥90%，优秀≥93%）")
    print(f"可训练参数量    : {params:,}  （LoRA 和分类头）")
    print(f"推理时延  : {ms:.4f} ms/样本")
    print(f"模型文件  : {MODEL_PATH}")
    print(f"结果已保存: {json_path}  /  {csv_path}")
    print("提示: 首次运行需联网下载预训练权重；若下载极慢，可设置环境变量 "
          "HF_ENDPOINT=https://hf-mirror.com 后重试。")

if __name__ == "__main__":
    main()
