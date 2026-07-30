import os
import sys
import glob

# Tự động nạp thư viện GPU của NVIDIA (sửa lỗi không nhận GPU)
if 'nvidia/cudnn' not in os.environ.get('LD_LIBRARY_PATH', ''):
    site_packages_dir = "/home/jep/Projects/CODE/.venv/lib/python3.11/site-packages"
    nv_libs = glob.glob(f"{site_packages_dir}/nvidia/*/lib")
    if nv_libs:
        os.environ['LD_LIBRARY_PATH'] = ":".join(nv_libs) + ":" + os.environ.get('LD_LIBRARY_PATH', '')
        os.execv(sys.executable, [sys.executable] + sys.argv)

import cv2
import numpy as np
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.layers import Input, Flatten, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.models import load_model
from tkinter import *
from PIL import Image, ImageTk
# =====================================================
# DANH SÁCH CLASS
# =====================================================

class_name = ['0 VND', '10.000 VND', '100.000 VND', '20.000 VND', '200.000 VND', '50.000 VND', '500.000 VND']

# =====================================================
# TẠO MODEL
# =====================================================

def get_model():
    model_vgg16_conv = VGG16(weights='imagenet', include_top=False, input_shape=(128, 128, 3))

    # Đóng băng layer
    for layer in model_vgg16_conv.layers:
        layer.trainable = False

    # Fully Connected
    x = Flatten(name='flatten')(model_vgg16_conv.output)
    x = Dense(512,activation='relu',name='fc1')(x)
    x = Dropout(0.5)(x)
    x = Dense(256,activation='relu',name='fc2')(x)
    x = Dropout(0.5)(x)
    x = Dense(7,activation='softmax',name='predictions')(x)

    # Compile
    my_model = Model(inputs=model_vgg16_conv.input,outputs=x)
    my_model.compile(loss='categorical_crossentropy',optimizer='adam',metrics=['accuracy'])
    return my_model

# =====================================================
# LOAD MODEL
# =====================================================

my_model = get_model()
my_model.load_weights("weights-48-0.99.keras")
my_model.summary()

# ===============================================
# UI SETUP (MODERN DARK THEME)
# ===============================================

window = Tk()
window.title('VIETNAMESE CURRENCY RECOGNITION')

try:
    window.state('zoomed') # Windows
except Exception:
    window.attributes('-zoomed', True) # Linux

BG_COLOR = '#121212'
PANEL_BG = '#1E1E1E'
TEXT_MAIN = '#FFFFFF'
TEXT_SUB = '#B3B3B3'
ACCENT = '#4DB8FF'

window.configure(bg=BG_COLOR)

# Main Container
main_container = Frame(window, bg=BG_COLOR)
main_container.pack(fill='both', expand=True, padx=40, pady=40)

# =====================================================
# LEFT PANEL (INFORMATION)
# =====================================================
left_panel = Frame(main_container, bg=PANEL_BG, padx=40, pady=40, highlightbackground="#333333", highlightthickness=1)
left_panel.pack(side='left', fill='y')

# Group Label
Label(left_panel, text='GROUP 1', font=('Segoe UI', 36, 'bold'), fg='#FFD700', bg=PANEL_BG).pack(pady=(0, 20))

# Text Information
Label(left_panel, text='COURSE PROJECT REPORT', font=('Segoe UI', 14, 'bold'), fg=ACCENT, bg=PANEL_BG).pack(pady=(20, 5))
Label(left_panel, text='VIETNAMESE CURRENCY\nRECOGNITION SYSTEM', font=('Segoe UI', 22, 'bold'), fg=TEXT_MAIN, bg=PANEL_BG, justify='center').pack(pady=(0, 20))

Label(left_panel, text='USING VGG16 NEURAL NETWORK', font=('Segoe UI', 12), fg=TEXT_SUB, bg=PANEL_BG).pack(pady=(0, 40))

Label(left_panel, text='HANOI UNIVERSITY OF INDUSTRY', font=('Segoe UI', 14, 'bold'), fg=TEXT_MAIN, bg=PANEL_BG).pack(pady=5)
Label(left_panel, text='SCHOOL OF ELECTRICAL & ELECTRONIC ENGINEERING', font=('Segoe UI', 11), fg=TEXT_SUB, bg=PANEL_BG).pack(pady=5)

Frame(left_panel, bg='#333333', height=2).pack(fill='x', pady=30) # Divider

Label(left_panel, text='INSTRUCTOR:', font=('Segoe UI', 11), fg=TEXT_SUB, bg=PANEL_BG).pack()
Label(left_panel, text='DR. NGUYEN THI THU', font=('Segoe UI', 16, 'bold'), fg=TEXT_MAIN, bg=PANEL_BG).pack(pady=(0, 20))

# =====================================================
# RIGHT PANEL (CAMERA & RESULTS)
# =====================================================
right_panel = Frame(main_container, bg=BG_COLOR)
right_panel.pack(side='left', expand=True, fill='both', padx=(40, 0))

# Camera Feed
camera_container = Frame(right_panel, bg=PANEL_BG, highlightbackground="#333333", highlightthickness=1, padx=20, pady=20)
camera_container.pack(expand=True, pady=(0, 30))

Label(camera_container, text="● LIVE CAMERA", font=('Segoe UI', 12, 'bold'), fg='#FF4D4D', bg=PANEL_BG).pack(anchor='w', pady=(0, 10))
panel = Label(camera_container, bg='black')
panel.pack()

# Result Banner
result_frame = Frame(right_panel, bg=PANEL_BG, highlightbackground="#333333", highlightthickness=1)
result_frame.pack(fill='x', ipady=20)

result_label = Label(result_frame, text="Waiting for currency...", font=('Segoe UI', 28, 'bold'), fg='#FF9800', bg=PANEL_BG)
result_label.pack(expand=True)

# =====================================================
# CAMERA LOGIC
# =====================================================

cap = cv2.VideoCapture(0)

def ctchinh():
    ret, image_org = cap.read()
    if ret:
        # Resize camera for UI
        image_disp = cv2.resize(image_org, dsize=None, fx=0.9, fy=0.9)

        # Preprocessing for Model
        image = image_org.copy()
        image = cv2.resize(image, dsize=(128, 128))
        image = image.astype('float') * 1./255
        image = np.expand_dims(image, axis=0)

        # Prediction
        predict = my_model.predict(image, verbose=0)
        max_prob = np.max(predict[0])
        class_idx = np.argmax(predict[0])

        # Result Display
        if (max_prob >= 0.6) and (class_idx != 0):
            currency = class_name[class_idx]
            text_display = f"DETECTED: {currency}  |  CONFIDENCE: {max_prob * 100:.1f}%"
            result_label.config(text=text_display, fg='#4CAF50') # Green
        else:
            result_label.config(text="Waiting for currency...", fg='#FF9800') # Orange

        # Show Camera
        image_disp = cv2.cvtColor(image_disp, cv2.COLOR_BGR2RGB)
        image_disp = ImageTk.PhotoImage(Image.fromarray(image_disp))
        panel.img = image_disp
        panel.config(image=image_disp)
        panel.image = image_disp

        # Lặp camera
        panel.after(10, ctchinh)

ctchinh()
window.mainloop()
