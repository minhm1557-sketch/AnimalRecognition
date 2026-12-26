
import io

import torch
import ollama

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile
)

from fastapi.middleware.cors import CORSMiddleware

from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from src.predict import load_model
from configs.config import DEVICE, IMAGE_SIZE


# ==============================
# 1. KHỞI TẠO BACKEND
# ==============================

app = FastAPI(
    title="Animal Recognition API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================
# 2. CẤU HÌNH LLM
# ==============================

LLM_MODEL = "llama3.2:3b"

llm_client = ollama.AsyncClient(
    host="http://127.0.0.1:11434"
)


async def ask_llm(
    question: str,
    animal_context: str = ""
):

    system_prompt = """
    Bạn là Jinx, một trợ lý AI chuyên về động vật.

    Nhiệm vụ:
    - Trả lời câu hỏi về động vật.
    - Sử dụng tiếng Việt.
    - Giải thích dễ hiểu, phù hợp với người mới học.
    - Cung cấp thông tin về đặc điểm, môi trường sống,
      thức ăn, sinh sản và tập tính của động vật.
    - Nếu không chắc chắn, hãy nói rõ điều đó.
    - Không tự nhận mình là bác sĩ thú y.
    """

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    if animal_context:

        messages.append({
            "role": "system",
            "content": (
                "Thông tin nhận diện từ CNN: "
                + animal_context
                + ". Hãy sử dụng thông tin này "
                "làm ngữ cảnh khi trả lời."
            )
        })

    messages.append({
        "role": "user",
        "content": question
    })

    response = await llm_client.chat(
        model=LLM_MODEL,
        messages=messages
    )

    return response.message.content


# ==============================
# 3. TIỀN XỬ LÝ ẢNH
# ==============================

_transform = transforms.Compose([

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    ),

])


# ==============================
# 4. TRANG CHỦ
# ==============================

@app.get("/")
def home():

    return {
        "status": "ok",
        "message": "Animal Recognition API is running"
    }


# ==============================
# 5. CHAT VÀ NHẬN DIỆN
# ==============================

@app.post("/chat")
async def chat(

    message: str = Form(default=""),

    image: UploadFile | None = File(default=None),

):

    animal_context = ""

    prediction = None

    confidence_value = None

    # --------------------------
    # TRƯỜNG HỢP CÓ ẢNH
    # --------------------------

    if image is not None:

        try:

            raw = await image.read()

            pil_image = Image.open(
                io.BytesIO(raw)
            ).convert("RGB")

        except (
            UnidentifiedImageError,
            OSError
        ):

            raise HTTPException(
                status_code=400,
                detail="Ảnh không hợp lệ."
            )

        try:

            model, class_names = load_model()

        except FileNotFoundError as exc:

            raise HTTPException(
                status_code=503,
                detail=str(exc)
            )

        tensor = (
            _transform(pil_image)
            .unsqueeze(0)
            .to(DEVICE)
        )

        with torch.no_grad():

            probs = torch.softmax(
                model(tensor),
                dim=1
            )[0]

            confidence, index = probs.max(
                dim=0
            )

        prediction = class_names[index.item()]

        confidence_value = float(
            confidence.item()
        )

        animal_context = (
            f"Loài động vật CNN dự đoán: {prediction}. "
            f"Độ tin cậy: {confidence_value:.2%}."
        )

    # --------------------------
    # XÁC ĐỊNH CÂU HỎI
    # --------------------------

    question = message.strip()

    if not question:

        if prediction:

            question = (
                f"Hãy giới thiệu về {prediction}, "
                "bao gồm đặc điểm, thức ăn và môi trường sống."
            )

        else:

            raise HTTPException(
                status_code=400,
                detail="Vui lòng nhập câu hỏi hoặc gửi ảnh."
            )

    # --------------------------
    # GỌI LLM
    # --------------------------

    try:

        reply = await ask_llm(
            question=question,
            animal_context=animal_context
        )

    except Exception as exc:

        print("LLM error:", repr(exc))

        raise HTTPException(
            status_code=503,
            detail=(
                "Không kết nối được Ollama. "
                "Hãy kiểm tra Ollama và mô hình đã được tải."
            )
        )

    # --------------------------
    # TRẢ KẾT QUẢ
    # --------------------------

    return {

        "reply": reply,

        "prediction": prediction,

        "confidence": confidence_value

    }


# ==============================
# 6. CHẠY SERVER
# ==============================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
