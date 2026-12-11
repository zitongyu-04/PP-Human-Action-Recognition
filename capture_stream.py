import cv2
import os
import time

# 填上刚才成功连接的 RTSP 地址
rtsp_url = "rtsp://admin:a88888888@192.168.220.7:554/Streaming/Channels/101"
save_dir = "captured_data/cam1_public"
os.makedirs(save_dir, exist_ok=True)

print(f"正在连接: {rtsp_url}")
cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("❌ 连接失败")
    exit()

frame_count = 0
save_count = 0
print("✅ 开始抓帧，按 Ctrl+C 停止...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("画面读取中断，尝试重连...")
        time.sleep(1)
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        continue

    frame_count += 1
    # 每 15 帧截一张（大概半秒一张，根据实际帧率调整）
    if frame_count % 15 == 0:
        file_path = os.path.join(save_dir, f"frame_{save_count:04d}.jpg")
        cv2.imwrite(file_path, frame)
        print(f"抓取: {file_path}")
        save_count += 1
        
        # 抓够 100 张就停（防止硬盘撑爆，先测通）
        if save_count >= 100:
            print("✅ 已抓取 100 张，测试结束！")
            break

cap.release()