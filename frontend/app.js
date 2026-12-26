// Set this to your Python API URL when the backend is ready, for example:
// const API_ENDPOINT = "http://localhost:8000/chat";
const API_ENDPOINT = "http://127.0.0.1:8000/chat";

const conversation = document.querySelector("#conversation");
const messages = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const imageInput = document.querySelector("#image-input");
const attachmentPreview = document.querySelector("#attachment-preview");
const previewImage = document.querySelector("#preview-image");
const attachmentName = document.querySelector("#attachment-name");

let selectedImage = null;
let isSending = false;

function scrollToLatest() {
  conversation.scrollTop = conversation.scrollHeight;
}

function addMessage({ sender, text = "", imageUrl = "", imageAlt = "Ảnh đã gửi" }) {
  const message = document.createElement("article");
  message.className = `message ${sender}`;

  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.textContent = sender === "user" ? "B" : "F";
  avatar.setAttribute("aria-hidden", "true");

  const content = document.createElement("div");
  content.className = "message-content";

  const name = document.createElement("div");
  name.className = "message-name";
  name.textContent = sender === "user" ? "Bạn" : "Jinx";

  const bubble = document.createElement("div");
  bubble.className = "message-bubble";

  if (imageUrl) {
    const image = document.createElement("img");
    image.className = "message-image";
    image.src = imageUrl;
    image.alt = imageAlt;
    bubble.append(image);
  }

  if (text) {
    const messageText = document.createElement("div");
    messageText.textContent = text;
    bubble.append(messageText);
  }

  content.append(name, bubble);
  message.append(avatar, content);
  messages.append(message);
  welcome.hidden = true;
  scrollToLatest();
  return message;
}

function setAttachment(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    addMessage({ sender: "assistant", text: "Vui lòng chọn một tệp hình ảnh." });
    imageInput.value = "";
    return;
  }

  selectedImage = file;
  previewImage.src = URL.createObjectURL(file);
  attachmentName.textContent = file.name;
  attachmentPreview.hidden = false;
  input.focus();
}

function clearAttachment() {
  if (previewImage.src.startsWith("blob:")) URL.revokeObjectURL(previewImage.src);
  selectedImage = null;
  previewImage.removeAttribute("src");
  attachmentName.textContent = "";
  attachmentPreview.hidden = true;
  imageInput.value = "";
}

function setSending(sending) {
  isSending = sending;
  sendButton.disabled = sending;
  input.disabled = sending;
  sendButton.setAttribute("aria-label", sending ? "Đang gửi" : "Gửi tin nhắn");
}

function addTypingIndicator() {
  const message = addMessage({ sender: "assistant" });
  const bubble = message.querySelector(".message-bubble");
  bubble.setAttribute("aria-label", "Jinx đang trả lời");
  bubble.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';
  return message;
}

async function getAssistantReply(messageText, image) {
  if (!API_ENDPOINT) {
    await new Promise((resolve) => window.setTimeout(resolve, 650));
    if (image) {
      return "Mình đã nhận được ảnh! Khi kết nối backend Python, Jinx sẽ phân tích hình ảnh và cung cấp thông tin về loài vật. Hiện tại đây là giao diện demo.";
    }
    return "Mình đã nhận được câu hỏi của bạn! Hãy kết nối backend Python để Jinx có thể trả lời dựa trên mô hình nhận diện động vật. Hiện tại đây là giao diện demo.";
  }

  const formData = new FormData();
  formData.append("message", messageText);
  if (image) formData.append("image", image);

  const response = await fetch(API_ENDPOINT, { method: "POST", body: formData });
  if (!response.ok) {
    throw new Error(`Máy chủ trả về lỗi ${response.status}.`);
  }

  const result = await response.json();
  if (typeof result.reply !== "string" || !result.reply.trim()) {
    throw new Error("Phản hồi từ máy chủ không có trường reply hợp lệ.");
  }
  return result.reply;
}

async function sendMessage() {
  if (isSending) return;
  const messageText = input.value.trim();
  const image = selectedImage;
  if (!messageText && !image) return;

  const imageUrl = image ? URL.createObjectURL(image) : "";
  addMessage({
    sender: "user",
    text: messageText,
    imageUrl,
    imageAlt: image ? image.name : "Ảnh đã gửi",
  });
  input.value = "";
  input.style.height = "auto";
  clearAttachment();
  setSending(true);

  const typingMessage = addTypingIndicator();
  try {
    const reply = await getAssistantReply(messageText, image);
    typingMessage.remove();
    addMessage({ sender: "assistant", text: reply });
  } catch (error) {
    typingMessage.remove();
    addMessage({
      sender: "assistant",
      text: `Không thể gửi tin nhắn: ${error.message} Vui lòng kiểm tra kết nối rồi thử lại.`,
    });
  } finally {
    setSending(false);
    input.focus();
  }
}

document.querySelector("#attach-button").addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", (event) => setAttachment(event.target.files[0]));
document.querySelector("#remove-attachment").addEventListener("click", clearAttachment);
sendButton.addEventListener("click", sendMessage);

input.addEventListener("input", () => {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 130)}px`;
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
});

document.querySelectorAll(".suggestion").forEach((button) => {
  button.addEventListener("click", () => {
    input.value = button.dataset.prompt;
    input.focus();
    input.dispatchEvent(new Event("input"));
  });
});

document.querySelector("#new-chat").addEventListener("click", () => {
  messages.replaceChildren();
  welcome.hidden = false;
  clearAttachment();
  input.value = "";
  input.focus();
});

document.querySelector("#sample-question").addEventListener("click", () => {
  input.value = "Làm thế nào để chăm sóc một chú mèo khỏe mạnh?";
  input.focus();
  input.dispatchEvent(new Event("input"));
});
