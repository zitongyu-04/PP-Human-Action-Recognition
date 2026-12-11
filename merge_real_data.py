import numpy as np, pickle, json, glob, os

all_data = []
all_labels = []

# 1. 加载开源跌倒数据 (Fall)
fall_jsons = glob.glob('results_fall-*.json')
for f_json in fall_jsons:
    with open(f_json, 'r') as f: data = json.load(f)
    seq_data = np.zeros((2, 50, 17, 1), dtype='float32')
    for t in range(min(len(data), 50)):
        flat = []
        def dig(obj):
            if isinstance(obj, (int, float)): flat.append(obj)
            elif isinstance(obj, (list, tuple)):
                for i in obj: dig(i)
            elif isinstance(obj, dict):
                if 'x' in obj: flat.append(obj['x'])
                if 'y' in obj: flat.append(obj['y'])
        dig(data[t])
        for v in range(17):
            if (v*2)+1 < len(flat):
                seq_data[0, t, v, 0] = flat[v*2]
                seq_data[1, t, v, 0] = flat[v*2+1]
    all_data.append(seq_data)
    all_labels.append((os.path.basename(f_json), 0)) # 0 代表跌倒

# 2. 加载真实办公场景正常数据 (Normal)
normal_json = 'det_keypoint_unite_image_results.json'
if os.path.exists(normal_json):
    with open(normal_json, 'r') as f: data = json.load(f)
    # 20 张真实图，每张图作为一个正常的序列
    for i in range(min(20, len(data))):
        seq_data = np.zeros((2, 50, 17, 1), dtype='float32')
        for t in range(min(len(data), 50)):
            flat = []
            def dig(obj):
                if isinstance(obj, (int, float)): flat.append(obj)
                elif isinstance(obj, (list, tuple)):
                    for i in obj: dig(i)
                elif isinstance(obj, dict):
                    if 'x' in obj: flat.append(obj['x'])
                    if 'y' in obj: flat.append(obj['y'])
            dig(data[t])
            for v in range(17):
                if (v*2)+1 < len(flat):
                    seq_data[0, t, v, 0] = flat[v*2]
                    seq_data[1, t, v, 0] = flat[v*2+1]
        all_data.append(seq_data)
        all_labels.append((f'normal_{i}', 1)) # 1 代表正常

if len(all_data) == 0:
    print('❌ 数据合成失败，没有找到源数据')
else:
    final_data = np.stack(all_data)
    np.save('real_train_data.npy', final_data)
    with open('real_train_label.pkl', 'wb') as f:
        pickle.dump(all_labels, f)
    print(f'✅ 融合成功！共包含 {len(fall_jsons)} 个跌倒样本 和 20 个正常样本。已保存为 real_train_data.npy')