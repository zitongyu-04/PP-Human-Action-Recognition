#!/bin/bash
# 一键运行多目标跟踪+属性识别+ReID全家桶脚本

# 1. 强制指定显卡路径
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 2. 执行 Pipeline 推理（拿一张真实图片跑）
python deploy/pipeline/pipeline.py \
    --config deploy/pipeline/config/infer_cfg_pphuman.yml \
    --image_file=/home/t4/UR_Fall_Real/fall-01-cam1-rgb/fall-01-cam1-rgb-004.png \
    --device=CPU \
    --run_mode=paddle

echo "✅ 全家桶推理完成！请去 output 文件夹查看带红框和属性的结果图。"