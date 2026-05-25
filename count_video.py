import cv2
import math  
import requests # <-- THƯ VIỆN MỚI ĐỂ GỬI TIN NHẮN
from ultralytics import YOLO

# ==========================================
# CẤU HÌNH TELEGRAM (BẠN THAY THÔNG TIN VÀO ĐÂY)
TELEGRAM_TOKEN = "8661162641:AAHVHBNaLeLBTL6C8SYmDpozpthfrybPmPw"
TELEGRAM_CHAT_ID = "6215526365"
# ==========================================

def send_to_telegram(image_path, caption):
    """Hàm tự động gửi ảnh và báo cáo qua Telegram"""
    print("Đang gửi báo cáo qua Telegram...")
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    
    try:
        with open(image_path, "rb") as image_file:
            payload = {
                "chat_id": TELEGRAM_CHAT_ID,
                "caption": caption
            }
            files = {
                "photo": image_file
            }
            response = requests.post(url, data=payload, files=files)
            
            if response.status_code == 200:
                print(" Đã gửi báo cáo thành công về telegram!")
            else:
                print(f" Lỗi khi gửi Telegram: {response.text}")
    except Exception as e:
        print(f" Lỗi hệ thống khi gửi tin: {e}")

def main():
    print(" Khởi tạo video và mô hình AI... Vui lòng đợi...")
    
    model = YOLO("runs/thuoc_model_v2/weights/best.pt")

    video_path = "video_thuoc_that.mp4" 
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Lỗi: Không thể mở được video!")
        return

    counted_ids = set()      
    total_initial = 0        
    is_initialized = False   
    track_history = {} 

    tracker_to_display = {} 
    last_positions = {}     
    next_display_id = 1

    print("Bắt đầu xử lý video... Nhấn 'q' để thoát.")

    last_frame_to_save = None # Biến mới để lưu lại bức ảnh cuối cùng

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        h, w = frame.shape[:2]
        line_x = int(w * 0.4) 

        results = model.track(frame, persist=True, tracker="custom_tracker.yaml", conf=0.5, verbose=False)

        if not is_initialized:
            total_initial = len(results[0].boxes)
            if total_initial > 0: 
                is_initialized = True

        annotated_frame = frame.copy()
        cv2.line(annotated_frame, (line_x, 0), (line_x, h), (255, 0, 0), 3)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()

            active_display_ids = set()
            unmapped_boxes = []
            
            for box, track_id in zip(boxes, track_ids):
                if track_id in tracker_to_display:
                    disp_id = tracker_to_display[track_id]
                    active_display_ids.add(disp_id)
                else:
                    unmapped_boxes.append((box, track_id))

            for box, track_id in unmapped_boxes:
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                found_old_id = None
                min_dist = 9999
                
                for old_id, (old_cx, old_cy) in last_positions.items():
                    if old_id not in active_display_ids: 
                        dist = math.hypot(cx - old_cx, cy - old_cy)
                        if dist < 80: 
                            if dist < min_dist:
                                min_dist = dist
                                found_old_id = old_id
                
                if found_old_id is not None:
                    disp_id = found_old_id 
                    tracker_to_display[track_id] = disp_id
                else:
                    disp_id = next_display_id 
                    tracker_to_display[track_id] = disp_id
                    next_display_id += 1
                    
                active_display_ids.add(disp_id)

            for box, track_id in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                disp_id = tracker_to_display[track_id]
                last_positions[disp_id] = (cx, cy) 

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                cv2.putText(annotated_frame, f"ID: {disp_id}", (x1, max(15, y1 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if disp_id in track_history:
                    prev_cx = track_history[disp_id]
                    if prev_cx >= line_x and cx < line_x:
                        if disp_id not in counted_ids:
                            counted_ids.add(disp_id)
                
                track_history[disp_id] = cx

        dem_duoc = len(counted_ids)
        con_lai = max(0, total_initial - dem_duoc) 

        cv2.putText(annotated_frame, f"Da phan loai: {dem_duoc}", (30, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.putText(annotated_frame, f"Chua phan loai: {con_lai}", (line_x + 30, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        # Lưu lại khung hình hiện tại trước khi resize để lúc gửi Telegram ảnh được sắc nét
        last_frame_to_save = annotated_frame.copy()

        annotated_frame = cv2.resize(annotated_frame, (0, 0), fx=0.6, fy=0.6)
        cv2.imshow("He Thong Dem Thuoc AI - Do An Tot Nghiep", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ===================================================================
    # XỬ LÝ KHI KẾT THÚC VIDEO (HOẶC NHẤN Q TẮT)
    # ===================================================================
    cap.release()
    cv2.destroyAllWindows()
    
    print(" Đã kết thúc ca làm việc.")
    
    # Chụp ảnh và gửi Telegram
    if last_frame_to_save is not None:
        image_name = "bao_cao_cuoi_ca.jpg"
        cv2.imwrite(image_name, last_frame_to_save) # Lưu ảnh ra ổ cứng
        
        # Tạo nội dung báo cáo thật chuyên nghiệp
        noi_dung = (
            " BÁO CÁO HỆ THỐNG KIỂM ĐẾM TỰ ĐỘNG\n"
            "-----------------------------------\n"
            f" Tổng số thuốc đầu vào: {total_initial} viên\n"
            f" Đã phân loại thành công: {dem_duoc} viên\n"
            f" Tồn đọng trên chuyền: {con_lai} viên\n"
            "-----------------------------------\n"
            " Trạng thái: Hoàn tất ca làm việc."
        )
        
        send_to_telegram(image_name, noi_dung)

if __name__ == '__main__':
    main()