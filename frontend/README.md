# Jinx - giao diện chat nhận diện động vật

Giao diện web tĩnh, không cần cài thư viện. Mở `index.html` bằng trình duyệt để chạy chế độ demo.

## Tính năng

- Gửi tin nhắn bằng Enter (Shift+Enter để xuống dòng).
- Chọn ảnh, xem trước và gửi ảnh cùng câu hỏi hoặc gửi ảnh riêng.
- Giao diện responsive cho máy tính và điện thoại.
- Khi chưa có backend, ứng dụng trả lời ở chế độ demo và không giả vờ nhận diện ảnh.

## Kết nối backend Python

Trong `app.js`, đặt `API_ENDPOINT` thành URL của API, ví dụ:

```js
const API_ENDPOINT = "http://localhost:8000/chat";
```

Giao diện gửi request `POST` dạng `multipart/form-data` với:

- `message`: nội dung người dùng (chuỗi, có thể rỗng nếu chỉ gửi ảnh).
- `image`: tệp ảnh (không có nếu chỉ gửi tin nhắn).

Backend trả JSON theo dạng:

```json
{ "reply": "Nội dung trả lời của trợ lý" }
```

Nếu frontend và backend chạy ở origin khác nhau, backend cần cấu hình CORS cho origin của frontend.
