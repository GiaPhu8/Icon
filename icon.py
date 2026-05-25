import os
import gc
import json
import tkinter as tk
from tkinter import messagebox

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from tensorflow.keras import backend as K
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Input, Dropout
from tensorflow.keras.utils import to_categorical


# =========================
# CẤU HÌNH
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CSV_PATH = os.path.join(BASE_DIR, "emoji_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "emoji_ann_model.keras")
LABEL_PATH = os.path.join(BASE_DIR, "emoji_labels.json")

IMG_SIZE = 28


# Tên tiếng Việt để hiển thị cho đẹp
VIETNAMESE_LABELS = {
    "smiley face": "mặt cười",
    "star": "ngôi sao",
    "sun": "mặt trời",
    "cloud": "đám mây",
    "moon": "mặt trăng",
    "flower": "bông hoa",
    "lightning": "tia sét",
    "rainbow": "cầu vồng",
    "snowflake": "bông tuyết"
}


# =========================
# 1. ĐỌC DATASET CSV
# =========================

def load_dataset():
    if not os.path.exists(CSV_PATH):
        messagebox.showerror(
            "Lỗi",
            "Không tìm thấy file emoji_dataset.csv.\n"
            "Hãy đặt file CSV cùng thư mục với file code."
        )
        raise FileNotFoundError("Không tìm thấy emoji_dataset.csv")

    print("Đang đọc dataset...")

    df = pd.read_csv(CSV_PATH)

    # 784 cột đầu là pixel, cột cuối là label
    x_data = df.drop("label", axis=1).values
    y_labels = df["label"].values

    # Chuẩn hóa pixel 0-255 về 0-1
    x_data = x_data.astype("float32") / 255.0

    # Tạo danh sách nhãn
    labels = sorted(list(set(y_labels)))

    label_to_index = {}
    index_to_label = {}

    for i, label in enumerate(labels):
        label_to_index[label] = i
        index_to_label[i] = label

    # Đổi label chữ thành số
    y_index = np.array([label_to_index[label] for label in y_labels])

    # One-hot giống bài MNIST
    y_data = to_categorical(y_index, num_classes=len(labels))

    with open(LABEL_PATH, "w", encoding="utf-8") as f:
        json.dump(index_to_label, f, ensure_ascii=False, indent=4)

    print("Tổng số ảnh:", len(x_data))
    print("Số loại emoji:", len(labels))
    print("Danh sách nhãn:", labels)

    return x_data, y_data, labels


# =========================
# 2. TẠO MODEL ANN
# =========================

def build_model(num_classes):
    model = Sequential()

    # Input 28x28 = 784 pixel giống MNIST
    model.add(Input(shape=(IMG_SIZE * IMG_SIZE,)))

    # ANN dùng các lớp Dense
    model.add(Dense(512, activation="relu"))
    model.add(Dropout(0.2))

    model.add(Dense(256, activation="relu"))
    model.add(Dropout(0.2))

    model.add(Dense(128, activation="relu"))

    # Output bằng số loại emoji
    model.add(Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer="rmsprop",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


# =========================
# 3. TRAIN MODEL
# =========================

def train_model():
    K.clear_session()
    gc.collect()

    x_train, y_train, labels = load_dataset()

    model = build_model(num_classes=len(labels))

    model.summary()

    model.fit(
        x_train,
        y_train,
        epochs=15,
        batch_size=32,
        validation_split=0.1,
        shuffle=True
    )

    model.save(MODEL_PATH)

    print("Đã lưu model:", MODEL_PATH)
    print("Đã lưu labels:", LABEL_PATH)

    return model


# =========================
# 4. LOAD MODEL
# =========================

def load_labels():
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    index_to_label = {}

    for key, value in data.items():
        index_to_label[int(key)] = value

    return index_to_label


def prepare_model():
    if os.path.exists(MODEL_PATH) and os.path.exists(LABEL_PATH):
        print("Đang load model đã train...")
        model = load_model(MODEL_PATH)
        labels = load_labels()
        return model, labels
    else:
        print("Chưa có model, bắt đầu train mới...")
        model = train_model()
        labels = load_labels()
        return model, labels


model, index_to_label = prepare_model()


# =========================
# 5. APP VẼ BẰNG CHUỘT
# =========================

class EmojiANNApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Nhận Dạng Emoji Bằng ANN")
        self.root.geometry("620x640")
        self.root.resizable(False, False)

        self.canvas_size = 360

        self.title_label = tk.Label(
            root,
            text="AI Nhận Dạng Emoji Bằng ANN",
            font=("Arial", 20, "bold")
        )
        self.title_label.pack(pady=10)

        self.note_label = tk.Label(
            root,
            text="Vẽ emoji đơn giản trên khung đen, sau đó nhấn Dự đoán",
            font=("Arial", 12),
            fg="gray"
        )
        self.note_label.pack()

        self.canvas = tk.Canvas(
            root,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            cursor="pencil"
        )
        self.canvas.pack(pady=15)

        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.last_x = None
        self.last_y = None

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_position)

        self.result_label = tk.Label(
            root,
            text="Kết quả dự đoán: ...",
            font=("Arial", 16, "bold"),
            fg="blue"
        )
        self.result_label.pack(pady=12)

        button_frame = tk.Frame(root)
        button_frame.pack(pady=10)

        self.predict_button = tk.Button(
            button_frame,
            text="Dự đoán",
            font=("Arial", 14, "bold"),
            width=12,
            command=self.predict
        )
        self.predict_button.grid(row=0, column=0, padx=8)

        self.clear_button = tk.Button(
            button_frame,
            text="Xóa",
            font=("Arial", 14, "bold"),
            width=12,
            command=self.clear
        )
        self.clear_button.grid(row=0, column=1, padx=8)

        self.retrain_button = tk.Button(
            button_frame,
            text="Train lại",
            font=("Arial", 14, "bold"),
            width=12,
            command=self.retrain
        )
        self.retrain_button.grid(row=0, column=2, padx=8)

    def paint(self, event):
        x = event.x
        y = event.y

        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(
                self.last_x,
                self.last_y,
                x,
                y,
                fill="white",
                width=12,
                capstyle=tk.ROUND,
                smooth=True
            )

            self.draw.line(
                (self.last_x, self.last_y, x, y),
                fill=255,
                width=12
            )

        self.last_x = x
        self.last_y = y

    def reset_position(self, event):
        self.last_x = None
        self.last_y = None

    def clear(self):
        self.canvas.delete("all")

        self.image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.draw = ImageDraw.Draw(self.image)

        self.result_label.config(text="Kết quả dự đoán: ...")

    def preprocess_canvas_image(self):
        img = self.image

        # Cắt vùng có nét vẽ để emoji nằm giữa
        bbox = img.getbbox()

        if bbox is not None:
            img = img.crop(bbox)

            w, h = img.size
            size = max(w, h) + 80

            new_img = Image.new("L", (size, size), 0)

            paste_x = (size - w) // 2
            paste_y = (size - h) // 2

            new_img.paste(img, (paste_x, paste_y))
            img = new_img

        # Resize về 28x28 giống dataset
        img = img.resize((IMG_SIZE, IMG_SIZE))

        img = ImageOps.autocontrast(img)

        arr = np.array(img).astype("float32") / 255.0

        # Reshape thành 1 ảnh, 784 pixel
        arr = arr.reshape(1, IMG_SIZE * IMG_SIZE)

        return arr

    def predict(self):
        arr = self.preprocess_canvas_image()

        preds = model.predict(arr, verbose=0)[0]

        best_index = int(np.argmax(preds))
        best_label_en = index_to_label[best_index]
        best_label_vi = VIETNAMESE_LABELS.get(best_label_en, best_label_en)

        confidence = preds[best_index] * 100

        self.result_label.config(
            text=f"Kết quả dự đoán: {best_label_vi} ({confidence:.2f}%)"
        )

    def retrain(self):
        answer = messagebox.askyesno(
            "Train lại model",
            "Bạn có chắc muốn train lại model không?\nViệc này có thể mất vài phút."
        )

        if answer:
            global model, index_to_label

            try:
                del model
            except:
                pass

            K.clear_session()
            gc.collect()

            if os.path.exists(MODEL_PATH):
                os.remove(MODEL_PATH)

            if os.path.exists(LABEL_PATH):
                os.remove(LABEL_PATH)

            model = train_model()
            index_to_label = load_labels()

            messagebox.showinfo("Hoàn tất", "Đã train lại model thành công.")


# =========================
# 6. CHẠY APP
# =========================

if __name__ == "__main__":
    root = tk.Tk()
    app = EmojiANNApp(root)
    root.mainloop()