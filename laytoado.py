import cv2
import numpy as np

# Đọc 1 frame từ video của bạn
cap = cv2.VideoCapture("wrong_lane4.mp4")
success, frame = cap.read()
if not success:
    print("Không đọc được video!")
    exit()

# Danh sách để lưu tọa độ
pts = []

def draw_points(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        pts.append((x, y))
        print(f"Đã thêm điểm: ({x}, {y})")
        # Vẽ điểm vừa chọn
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
        # Nếu đã có 4 điểm, nối lại thành hình
        if len(pts) == 4:
            cv2.polylines(frame, [np.array(pts, np.int32)], True, (0, 255, 0), 2)
        cv2.imshow("Canh chinh lan", frame)

cv2.imshow("Canh chinh lan", frame)
cv2.setMouseCallback("Canh chinh lan", draw_points)
print("Click 4 điểm theo thứ tự: Trên-Trái, Trên-Phải, Dưới-Phải, Dưới-Trái")
cv2.waitKey(0)
cv2.destroyAllWindows()
print(f"Tọa độ mới của bạn: {pts}")