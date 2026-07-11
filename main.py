import cv2
import numpy as np
from ultralytics import YOLO

#Load model YOLOv8s
model = YOLO('yolov8s.pt')

NHOM_1 = ['car', 'truck', 'bus']
NHOM_2 = ['motorcycle', 'bicycle']

# Định nghĩa vùng và loại làn
LIST_LANS = [
    {'coords': np.array([(556, 127), (625, 115), (1270, 534), (604, 715)], np.int32), 'type': 'nhom_1'},
    {'coords': np.array([(588, 515), (1120, 436), (1277, 714), (592, 714)], np.int32), 'type': 'nhom_1'},
    {'coords': np.array([(454, 68), (555, 151), (581, 715), (59, 718)], np.int32), 'type': 'nhom_2'},
    {'coords': np.array([(355, 462), (653, 507), (432, 573), (133, 561)], np.int32), 'type': 'cam'}
]


vehicle_memory = {}
violation_counter = {}

danh_sach_xe_vi_pham = {}

cap = cv2.VideoCapture("videos/wrong_lane8.mp4")

print("Đang xử lý video... Nhấn 'q' để thoát.")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    
    # theo vết và duy trì id ổn định
    results = model.track(frame, persist=True, tracker="botsort.yaml", conf=0.4, iou=0.5, verbose=False)
    annotated_frame = frame.copy()
    
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.int().cpu().tolist()
        ids = results[0].boxes.id.int().cpu().tolist()
        classes = results[0].boxes.cls.int().cpu().tolist()
        
        for i, vid in enumerate(ids):
            x1, y1, x2, y2 = boxes[i]
            center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
            raw_label = model.names[classes[i]]
            
            #giữ id ổn định dựa trên vị trí gần nhất
            stable_id = vid
            for sid, data in vehicle_memory.items():
                if np.linalg.norm(np.array(center) - np.array(data['last_pos'])) < 60:
                    stable_id = sid
                    break
            
            #Lọc nhãn ổn định để tránh nhảy nhãn khi bị che khuất
            if stable_id not in vehicle_memory:
                vehicle_memory[stable_id] = {'label_counts': {raw_label: 1}, 'last_pos': center, 'stable_class': raw_label}
            else:
                vehicle_memory[stable_id]['label_counts'][raw_label] = vehicle_memory[stable_id]['label_counts'].get(raw_label, 0) + 1
                vehicle_memory[stable_id]['last_pos'] = center
                vehicle_memory[stable_id]['stable_class'] = max(vehicle_memory[stable_id]['label_counts'], key=vehicle_memory[stable_id]['label_counts'].get)
            
            stable_label = vehicle_memory[stable_id]['stable_class']
            xe_nhom = 'nhom_1' if stable_label in NHOM_1 else ('nhom_2' if stable_label in NHOM_2 else 'khac')
            
            #Logic kiểm tra vi phạm làn
            foot_point = (int((x1 + x2) / 2), y2 - 20)
            is_violated = False
            for lan in LIST_LANS:
                if cv2.pointPolygonTest(lan['coords'], foot_point, False) >= 0:
                    if lan['type'] == 'cam':
                        is_violated = True
                    elif lan['type'] != xe_nhom and xe_nhom != 'khac':
                        is_violated = True
            
            if is_violated:
                violation_counter[stable_id] = violation_counter.get(stable_id, 0) + 1
            else:
                violation_counter[stable_id] = 0
            
            is_confirmed = violation_counter.get(stable_id, 0) > 5
            if is_confirmed:
                danh_sach_xe_vi_pham[stable_id] = stable_label # Lưu vào danh sách tổng
            
            #vẽ bounding box và nhãn
            color = (0, 0, 255) if is_confirmed else (0, 255, 0)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_frame, f"ID:{stable_id} {stable_label}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            if is_confirmed:
                cv2.putText(annotated_frame, "SAI LAN!", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Traffic Monitoring", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()

# in ra màn hình xe vi phạm
print("\n" + "="*40)
print("TỔNG KẾT CÁC XE VI PHẠM:")
if danh_sach_xe_vi_pham:
    for vid, label in danh_sach_xe_vi_pham.items():
        print(f" - Xe ID: {vid:03} | Nhãn: {label}")
else:
    print("Không có xe nào vi phạm.")
print("="*40)

#test 6