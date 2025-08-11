# Byte-Bert

<<<<<<< HEAD
基于BERT结构的字节级恶意网络流量识别项目

本项目围绕一种类BERT的全自编码器（encode-only）模型，对网络流量报文的每一个字节进行嵌入与序列建模，实现从自监督预训练（CPT/MLM）到下游任务（如恶意流量识别）的迁移学习完整流程。

---

## 目录结构
.
├── dataset.py # PcapByteDataset自定义数据集
├── model.py # ByteBertEncoder模型结构
│
├── cpt/ # CPT预训练阶段
│ ├── main.py # CPT自监督预训练主脚本
│ ├── model_parameters/ # 预训练BERT模型参数
│ ├── logs/ # 预训练日志
│ ├── loss_vis/ # 损失可视化
│
├── sft/ # SFT监督微调阶段
│ ├── main.py # SFT训练主脚本
│ ├── model_parameters/ # SFT阶段模型参数
│ ├── logs/ # SFT训练日志
│ ├── loss_vis/ # 损失与准确率曲线
│
├── data_preprocess/ # 数据预处理相关
│ ├── cpt_processed_data/ # CPT阶段原始与chunk分片数据
│ ├── sft_processed_data_no_chunks/ # SFT阶段训练/验证集
│
├── requirements.txt # Python依赖列表
└── README.md # 项目说明

---

## 环境依赖

建议使用如下环境安装（PyTorch 1.10+，推荐GPU）：

```bash
pip install -r requirements.txt

数据说明
CPT（预训练阶段）：
需准备目录 data_preprocess/cpt_processed_data/CHUNK/chunks/features_*.npy
每个文件为 [样本数, 序列长度] 形状，元素为 0~259 的字节ID。
SFT（下游监督阶段）：
需准备 data_preprocess/sft_processed_data_no_chunks/train_features.npy, train_labels.npy, val_features.npy, val_labels.npy
train_features/val_features 为 [num_samples, seq_len] 数组，train_labels/val_labels 为 [num_samples,] 整数标签。
训练流程
1. CPT自监督预训练
进入 cpt/ 文件夹，运行：

python main.py
按BERT的方式，在大规模流量片段（字节序列）做MLM掩码任务。
分块训练，每块数据1:9做val/train。
每epoch及每chunk保存loss曲线与参数。
2. SFT下游监督微调
进入 sft/ 文件夹，运行：

python main.py
加载CPT预训练权重（不含分类头）。
用划分好的有标签训练集做分类（如恶意/正常/其他多类）。
记录每epoch精度和loss，可灵活调整类别数。
可视化与结果追踪
训练与验证的loss、acc全自动保存为曲线(PNG)。
日志写入CSV，可直接按epoch查询表现。
权重定期存档可用于模型分析、迁移等。
自定义参数与扩展
所有关键超参数（类别数、学习率、batch大小等）可直接在主脚本配置。
Model/DataLoader均可灵活复用与扩展，适应不同流量识别场景。
提供易用的数据转换、mask策略，可根据实际情况改写。
=======
>>>>>>> b04764d7c7cce95638adbc4393da4f904436cddb
