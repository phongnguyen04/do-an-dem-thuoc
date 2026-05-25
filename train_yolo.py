from ultralytics import YOLO

def main():
    print("Bắt đầu khởi động AI...")
    
    # Load mô hình kiến trúc cơ sở (bạn đã có sẵn file yolov8n.pt rồi)
    model = YOLO("yolov8n.pt") 

    print("Bắt đầu quá trình huấn luyện (Training)...")
    
    # Bắt đầu cho AI học từ file data.yaml
    results = model.train(
        data="dataset/data.yaml",  # Bản đồ chỉ đường đến dữ liệu
        epochs=50,                 # Số lần học đi học lại toàn bộ 198 ảnh
        imgsz=640,                 # Kích thước ảnh chuẩn YOLO
        batch=8,                   # Đưa 8 ảnh vào học cùng lúc (Giảm xuống 4 nếu máy báo lỗi hết RAM)
        device="cpu",              # Dùng CPU để train (Nếu máy bạn có Card rời NVIDIA thì đổi thành device=0)
        project="runs",            # Thư mục lưu kết quả
        name="thuoc_model_chinh_thuc" # Tên phiên bản
    )
    
    print("Huấn luyện hoàn tất! Quá đỉnh!")

if __name__ == '__main__':
    # Bắt buộc phải có khối if __name__ == '__main__' này khi chạy Train trên Windows
    main()