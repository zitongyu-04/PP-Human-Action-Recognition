import json
import numpy as np
import pickle

json_path = "annotations/det_keypoint_unite_image_results.json"

with open(json_path, 'r') as f:
    data = json.load(f)

# 万能解析函数：专门对付各种奇怪的嵌套
def extract_coords(obj):
    coords = []
    # 如果是数字，直接返回
    if isinstance(obj, (int, float)):
        return [obj]
    # 如果是列表或元组，递归往下挖
    if isinstance(obj, (list, tuple)):
        for item in obj:
            coords.extend(extract_coords(item))
    # 如果是字典，尝试找 x, y
    elif isinstance(obj, dict):
        if 'x' in obj and 'y' in obj:
            coords.extend([obj['x'], obj['y']])
    return coords

T = 50
V = 17
C = 2
seq_data = np.zeros((C, T, V, 1), dtype='float32')

# 看看最外层是不是字典
if isinstance(data, dict):
    for key in data.keys():
        if isinstance(data[key], list):
            data = data[key]
            break

# 开始逐帧解析
for t in range(min(len(data), T)):
    frame = data[t]
    # 把这一帧里所有的数字全揪出来（比如 x1, y1, x2, y2...）
    raw_nums = extract_coords(frame)
    
    # 每两个数字组成一个点 (x, y)
    for v in range(V):
        idx = v * 2
        if idx + 1 < len(raw_nums):
            seq_data[0, t, v, 0] = raw_nums[idx]     # x
            seq_data[1, t, v, 0] = raw_nums[idx + 1] # y

# 扩展样本数并保存
N = 10
final_data = np.tile(seq_data, (N, 1, 1, 1, 1))
np.save("real_train_data.npy", final_data)

# 生成标签
labels = [(str(i), 0) for i in range(N)]
with open("real_train_label.pkl", "wb") as f:
    pickle.dump(labels, f)

print("数据解析完成！real_train_data.npy 已生成。")