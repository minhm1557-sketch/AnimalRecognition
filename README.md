# Animal Recognition

## Cấu trúc dự án

```text
project1/
├── configs/
│   ├── config.py
│   └── class_names.json
├── dataset/
│   ├── clean_images/
│   ├── raw_data/
│   ├── train/
│   ├── val/
│   └── test/
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── models/
├── utils/
├── frontend/
├── main.py
├── requirements.txt
└── .gitignore
```

Ba thư mục `dataset/train`, `dataset/val` và `dataset/test` cần có cùng các thư mục lớp; mỗi lớp cần chứa ảnh tương ứng. `dataset/clean_images` là dữ liệu đã làm sạch, còn `configs/class_names.json` là danh sách tên loài tham khảo.

## Cài đặt

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Huấn luyện, đánh giá và dự đoán

Chạy các lệnh sau từ thư mục gốc `AnimalReconition`:

```powershell
python -m src.train
python -m src.evaluate
python -m src.predict "duong_dan_den_anh"
```

Trọng số được lưu tại `models/animal_model.pth`.

## Chạy API cho giao diện

```powershell
uvicorn main:app --reload
```

API: `http://127.0.0.1:8000/chat`.

Mở `frontend/index.html` bằng trình duyệt. Nếu trình duyệt chặn request khi mở file trực tiếp, chạy frontend bằng:

```powershell
cd frontend
python -m http.server 5500
```

Sau đó mở `http://127.0.0.1:5500`.
