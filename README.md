# ByteBERT

基于BERT结构的字节级网络流量/恶意流量识别

本项目为字节级报文建模和恶意流量检测设计，采用类似BERT的Encoder Only结构。流程包括自监督CPT预训练与下游SFT微调分类任务，覆盖数据处理、模型构建、训练/验证、日志输出等全流程。

---

## 目录结构

```plaintext
encoder_only/
├── cpt/
│   ├── data_preprocess/
│   │   ├── pcap_to_npy_chunks.py        # PCAP分块转npy特征脚本（CPT用）
│   │   ├── pcap_to_npy_no_chunks.py     # PCAP合并单文件npy特征（CPT无分块用）
│   │   └──pcap_to_numpy.py              # 其它npy数据生成脚本
│   ├── cpt_run.py                       # CPT分块训练入口
│   ├── cpt_run_no_chunks.py             # CPT无分块训练入口
│   ├── encoder_model.py                 # ByteBERT编码器结构
│   ├── encoder_model_checkpoint.py      # 带有checkpoint版本的模型结构，节省显存
│   │── PacketByteDataset.py             # dataset模块
│   ├── output.log                       # 训练运行日志
│   └── output_no_chunks.log             # 无分块版本日志
│
├── sft/
│   ├── data_preprocess/
│   │   └── pcap_to_npy_no_chunks.py     # PCAP生成下游SFT npy脚本
│   ├── PacketByteDataset.py             # dataset模块
│   ├── encoder_model.py                 # ByteBERT结构（与CPT保持同步）
│   └── sft_run.py                       # 下游有监督训练主脚本
│
├── README.md                            # 本说明文档
└── requirements.txt                     # 依赖清单
```

---

## 数据准备

本实验raw_data中使用的数据采用公开数据集，将带有不同种类流量pcap的文件夹放入raw_data文件夹，分别运行data_process下对应的数据预处理脚本获得训练数据

## 主要模块说明

encoder_model.py ：ByteBERT编码器主结构；
PacketByteDataset.py ：数据集读取和Mask、标签处理；
cpt_run.py/cpt_run_no_chunks.py ：CPT预训练主流程；
sft_run.py ：SFT下游有监督训练流程；
日志（.log）/权重/可视化输出自动保存于相应目录；
data_preprocess ：从raw_data文件夹中获取原始数据进行数据预处理

## 实验运行

实验使用设备为A100显卡40GB运行显存，模型参数量约为85M，因此训练考虑不分块并且不使用checkpoint方法，使用显存换取运算效率

预训练运行：
cd encoder_only/cpt
python cpt_run_no_chunks.py

后训练运行：
cd encoder_only/sft
python sft_run.py

## 运行结果

训练与验证过程均输出loss和准确率日志
支持保存为csv/图片，便于后续可视化分析与复现，两个阶段的运行结果会分别保存至对应目录下的cpt_run/sft_run文件夹下

本实验sft最终选取三类数据：1、模型预训练见过的数据。2、模型预训练见过相同类别的数据但不是原数据。3、模型没有见过的类别数据

预训练过程的loss见output_no_chunks.log文件所示，最终三类数据均实现了准确判别，结果图见sft_test_conf_matrix.png

# 未来开发计划

1、将多分类任务改成多标签分类任务，增加多任务损失联合优化

2、预训练过程加入真实混合流量类型验证模型效果，提升鲁棒性

3、引入恶意流量数据集，不局限于业务应用流量分类内容
