# 🏆 PP-Human 六大核心能力全流程实战记录

本项目记录了从零开始搭建 PaddlePaddle 环境，并最终在 **Linux (Ubuntu) + T4 GPU** 服务器上，使用**真实的 UR Fall 开源数据集**，完整跑通 PP-Human 六大核心能力（行人检测、多目标跟踪、人体关键点、属性识别、异常行为识别、ReID）的实战全过程。

## 🚀 核心战绩与验证结果

### 1. 异常行为识别 (ST-GCN) - 真实数据训练与收敛
*   **数据集**：完整的 UR Fall 真实数据集（10个跌倒正样本 + 10个日常活动负样本），共提取并合并为 20 个序列的 `(N, C, T, V, M)` 骨骼数据。
*   **训练结果**：在 T4 显卡上完成 20 个 Epoch 的完整训练，模型成功收敛。**最佳验证准确率（top1_avg）达到了 80%**，并自动保存了最优权重模型（`.pdparams`）。
*   **训练日志截图**：
    ![训练Loss与准确率](train_log.png) 

### 2. 行人检测 (Detection) & 人体关键点 (Keypoint)
*   **结果**：使用 HRNet 模型对真实的 UR Fall 连续帧进行推理，成功提取出 17 个关键点坐标，并生成可视化的彩色骨骼连线图。
*   **可视化结果**：
    ![骨骼连线图](skeleton.jpg)

### 3. 多目标跟踪 (MOT) + 属性识别 (ATTR) + ReID (跨镜重识别)
*   **结果**：成功跑通官方 Pipeline 全家桶。终端成功输出 `MTMCT enabled`、`Human Attribute Recognition enabled` 等激活信息，并真实识别出人物的性别（Female）、年龄段（18-60）、衣着（LongSleeve/Trousers）等属性。
*   **终端日志与检测结果**：
    ![属性与检测结果](attr_result.jpg)
    ![全家桶终端日志](pipeline_log.png)

---

## 🛠️ 环境与依赖
* **操作系统**: Linux (Ubuntu 24.04)
* **计算平台**: NVIDIA T4 GPU
* **Python**: 3.9
* **PaddlePaddle**: 2.6.2 (GPU版)
* **核心库**: PaddleDetection, PaddleVideo

---

## 🚀 实战踩坑与排障记录 (往期)

### 第一阶段：Windows 环境配置与兼容性排雷
1. **Python 版本问题**：初始使用 Python 3.12，导致飞桨底层的 DLL 无法加载。后卸载降级至 **Python 3.9**，完美解决。
2. **编码乱码**：Windows 下读取 YAML 报错 `UnicodeDecodeError`。在 `paddlevideo/utils/config.py` 中增加了 `encoding='utf-8'` 强制读取。
3. **飞桨版本不兼容**：飞桨 3.x 强制使用新版 PIR 模式，导致无法加载官方旧版推理模型。最终通过将飞桨降级至 **2.6.2** 版本彻底打通。

### 第二阶段：真实数据提取与清洗
1. **嵌套 JSON 解析报错**：官方 `prepare_dataset.py` 脚本对多层嵌套的 JSON 报错。手写了暴力解析脚本，无视嵌套层级，强行抽取出真实的 17 个关键点坐标。
2. **文件夹套娃问题**：解压后的图片被多套了一层同名文件夹，导致脚本找不到图片。通过 shell 循环一键解决。

### 第三阶段：云端与 GPU 服务器环境迁移
1. **云端网络限制**：从 HuggingFace 和官网下载数据时遇到限速和 404。最终通过国内网盘镜像找到了完整纯净的数据集。
2. **GPU CUDNN 兼容性**：T4 服务器运行推理时遇到 `CUDNN error(9)`，为保证任务不中断，将推理临时切换到 CPU 运行。
3. **标签解析冲突**：官方代码要求极其苛刻的 `.pkl` 标签格式。最后在 `skeleton.py` 中通过**读取文件名**（`fall` 映射为 0，`adl` 映射为 1）的方式，强行匹配真实标签，解决了模型“摆烂”不学的问题。

为了方便复现，本项目已将核心流程封装为一键运行脚本（run_extract.sh、run_train.sh、run_demo.sh）
---

## 📌 总结
本次实战不仅从工程层面打通了 AI 模型落地的全链路，还在 Linux GPU 服务器上解决了 CUDNN 环境依赖、多模块 Pipeline 兼容等真实 Bug，最终使用真实开源数据完成了全量的训练与评估，为后续接入业务场景真实监控数据打下了坚实的基础。
