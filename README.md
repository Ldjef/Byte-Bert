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

本实验raw_data中使用的数据采用公开数据集，将带有不同种类流量pcap的文件夹放入raw_data文件夹

## 主要模块说明

encoder_model.py ：ByteBERT编码器主结构；
PacketByteDataset.py ：数据集读取和Mask、标签处理；
cpt_run.py/cpt_run_no_chunks.py ：CPT预训练主流程；
sft_run.py ：SFT下游有监督训练流程；
日志（.log）/权重/可视化输出自动保存于相应目录；
data_preprocess ：从raw_data文件夹中获取原始数据进行数据预处理