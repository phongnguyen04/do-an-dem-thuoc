import cv2
import os

def main():
    # 1. Tạo một thư mục mới để chứa ảnh có thước
    save_dir = "dataset/anh_co_thuoc"
    os.makedirs(save_dir, exist_ok=True)

    # 2. Mở video đang gạt thước
    video_path = "video_thuoc_that.mp4"
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Lỗi: Không thể mở video!")
        return

    # Lấy tốc độ khung hình của video (thường là 30 hình/giây)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Tính toán để 1 giây chỉ lấy 2 ảnh (Lấy mỗi ảnh cách nhau nửa giây)
    frame_skip = fps // 2 

    frame_count = 0
    saved_count = 0

    print("Đang tự động cắt ảnh... Vui lòng đợi...")

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break
        
        # Cứ đúng khoảng cách thì mới lưu 1 ảnh
        if frame_count % frame_skip == 0:
            filename = os.path.join(save_dir, f"thuoc_bi_che_{saved_count:03d}.jpg")
            cv2.imwrite(filename, frame)
            saved_count += 1
            
        frame_count += 1

    cap.release()
    print(f"Quá trình hoàn tất! Đã lưu {saved_count} bức ảnh vào thư mục: {save_dir}")
    print("Bây giờ bạn hãy vào đó, xóa đi những ảnh KHÔNG CÓ thước nhé!")

if __name__ == '__main__':
    main()