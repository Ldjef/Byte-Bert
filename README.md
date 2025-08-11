# ByteBERT

基于BERT结构的字节级流量识别分类模型

本项目实现了一个面向网络流量报文的字节建模BERT（Encoder Only）模型体系，核心包括自监督CPT预训练与下游SFT有监督分类流程。适用于流量安全、异常检测等场景。

---

## 目录结构

```plaintext
encoder_only/
├── cpt/                        # CPT自监督预训练相关
│   ├── cpt_run/                # 训练日志和可视化输出
│   ├── cpt_run_no_chunks/
│   ├── data_preprocess/        # 预处理CPT输入特征（内含数据处理文件，有分块和不分块两种方法）
│   ├── model_parameters/       # 模型参数（预训练）
│   ├── model_parameters_no_chunks/
│   ├── cpt_run.py              # 分块MLM预训练脚本
│   ├── cpt_run_no_chunks.py    # 单文件/无分块训练脚本
│   ├── encoder_model_checkpoint.py
│   ├── encoder_model.py        # BERT编码器结构
│   ├── PacketByteDataset.py    # 字节数据集定义
│   ├── test.py                 # CPT模型测试脚本
│   ├── output.log
│   └── output_no_chunks.log
│
├── sft/                        # SFT下游有监督任务
│   ├── data_preprocess/        # SFT有监督数据/标签（内含不分块方法）
│   ├── model_parameters/       # SFT微调模型参数
│   ├── sft_run/                # SFT日志/可视化
│   ├── encoder_model.py        # 同步CPT结构
│   ├── PacketByteDataset.py    # 字节数据集定义
│   ├── sft_run.py              # SFT训练主脚本
│   ├── test_run.py             # SFT阶段评测脚本
│
├── raw_data/                   # 抓包原始数据存放处（示例）
├── requirements.txt            # 环境依赖
└── README.md                   # 项目说明

