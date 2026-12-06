import numpy as np
import tf_keras
from PIL import Image
import tkinter as tk
from tkinter import filedialog, ttk

#це мій код який я робив на занятті, все працює, а нижче код де ШІ просто зробила вигляд як окреме вікно, надіюсь так норм буде
# model = tf_keras.models.load_model(
#     "model/keras_model.h5",
#     compile=False)
#
# with open("model/labels.txt") as file:
#     class_names=[
#         line.strip().split(" ",1)[-1]
#         for line in file
#     ]
#
# image = Image.open("test_images/images.png").convert("RGB")
# image = image.resize((224,224))
# image_array = np.asarray(image,dtype=np.float32)
# image_array = (image_array/127.5) - 1
#
# image_array = np.expand_dims(image_array, axis=0)
#
# predictions = model.predict(image_array)
# index = np.argmax(predictions[0])
#
# print("Об'єкт", class_names[index])
# print("Впевненість ", predictions[0][index] * 100, " %")

model = tf_keras.models.load_model(
    "model/keras_model.h5",
    compile=False)

with open("model/labels.txt", encoding="utf-8") as file:
    class_names = [
        line.strip().split(" ", 1)[-1]
        for line in file
    ]


def predict_image():
    file_path = filedialog.askopenfilename(
        filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp")]
    )
    if not file_path:
        return

    status_label.config(text="Аналізую...", fg="#94a3b8")
    root.update_idletasks()

    image = Image.open(file_path).convert("RGB")
    image = image.resize((224, 224))
    image_array = np.asarray(image, dtype=np.float32)
    image_array = (image_array / 127.5) - 1

    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)
    index = np.argmax(predictions[0])
    confidence = float(predictions[0][index] * 100)

    status_label.config(text="Готово", fg="#22c55e")
    object_value.config(text=class_names[index])
    conf_value.config(text=f"{confidence:.2f} %")
    conf_bar["value"] = confidence


# --- Стилі та вікно ---
BG_DARK = "#0f172a"
BG_CARD = "#1e293b"
BORDER_COLOR = "#334155"
TEXT_MAIN = "#f8fafc"
TEXT_MUTED = "#94a3b8"
ACCENT = "#38bdf8"
ACCENT_HOVER = "#0284c7"

root = tk.Tk()
root.title("Класифікатор зображень")
root.geometry("420x300")
root.minsize(380, 280)
root.configure(bg=BG_DARK)

style = ttk.Style(root)
style.theme_use("clam")

style.configure(
    "Accent.TButton",
    font=("Segoe UI", 11, "bold"),
    foreground="#0f172a",
    background=ACCENT,
    borderwidth=0,
    focusthickness=0,
    padding=(18, 10),
)
style.map(
    "Accent.TButton",
    background=[("active", ACCENT_HOVER), ("pressed", ACCENT_HOVER)],
    foreground=[("active", "#ffffff"), ("pressed", "#ffffff")],
)

style.configure(
    "Confidence.Horizontal.TProgressbar",
    troughcolor=BG_DARK,
    background="#22c55e",
    bordercolor=BORDER_COLOR,
    lightcolor="#22c55e",
    darkcolor="#16a34a",
    thickness=10,
)

# Заголовок
header = tk.Label(
    root,
    text="Розпізнавання об'єкта",
    font=("Segoe UI", 16, "bold"),
    bg=BG_DARK,
    fg=TEXT_MAIN,
)
header.pack(pady=(18, 4))

status_label = tk.Label(
    root,
    text="Оберіть файл для перевірки",
    font=("Segoe UI", 9),
    bg=BG_DARK,
    fg=TEXT_MUTED,
)
status_label.pack(pady=(0, 12))

# Кнопка
btn = ttk.Button(
    root,
    text="Обрати зображення",
    style="Accent.TButton",
    command=predict_image,
)
btn.pack(pady=(0, 14))

# Картка результату
card = tk.Frame(
    root,
    bg=BG_CARD,
    highlightbackground=BORDER_COLOR,
    highlightthickness=1,
    padx=18,
    pady=14,
)
card.pack(fill="x", padx=28, pady=(0, 16))

row1 = tk.Frame(card, bg=BG_CARD)
row1.pack(fill="x")
tk.Label(
    row1, text="Об'єкт:", font=("Segoe UI", 11), bg=BG_CARD, fg=TEXT_MUTED
).pack(side="left")
object_value = tk.Label(
    row1, text="—", font=("Segoe UI", 12, "bold"), bg=BG_CARD, fg=ACCENT
)
object_value.pack(side="right")

row2 = tk.Frame(card, bg=BG_CARD)
row2.pack(fill="x", pady=(6, 8))
tk.Label(
    row2, text="Впевненість:", font=("Segoe UI", 11), bg=BG_CARD, fg=TEXT_MUTED
).pack(side="left")
conf_value = tk.Label(
    row2, text="0.00 %", font=("Segoe UI", 11, "bold"), bg=BG_CARD, fg=TEXT_MAIN
)
conf_value.pack(side="right")

conf_bar = ttk.Progressbar(
    card,
    style="Confidence.Horizontal.TProgressbar",
    orient="horizontal",
    mode="determinate",
    maximum=100,
    value=0,
)
conf_bar.pack(fill="x")

root.mainloop()
