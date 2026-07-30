import os
import sys
import glob

# Tự động nạp thư viện GPU của NVIDIA (sửa lỗi không nhận GPU)
if 'nvidia/cudnn' not in os.environ.get('LD_LIBRARY_PATH', ''):
    site_packages_dir = "/home/jep/Projects/CODE/.venv/lib/python3.11/site-packages"
    nv_libs = glob.glob(f"{site_packages_dir}/nvidia/*/lib")
    if nv_libs:
        os.environ['LD_LIBRARY_PATH'] = ":".join(nv_libs) + ":" + os.environ.get('LD_LIBRARY_PATH', '')
        os.execv(sys.executable, [sys.executable] + sys.argv) # Khởi động lại script với cấu hình mới

from os import listdir
import cv2
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer
from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.layers import Input, Flatten, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator

raw_folder = "data/" # lấy dữ liệu từ file data đã được tạo từ file makedata
def save_data(raw_folder=raw_folder):
    print("Bắt đầu xử lý ảnh...")
    pixels = []
    labels = []
    # Lặp qua các folder con trong thư mục raw
    for folder in listdir(raw_folder):
        if folder!='.DS_Store':
            print("Folder=",folder)
            # Lặp qua các file trong từng thư mục chứa các em
            for file in listdir(raw_folder  + folder):
                if file!='.DS_Store':
                    print("File=", file)
                    pixels.append(cv2.resize(cv2.imread(raw_folder  + folder +"/" + file),dsize=(128,128)))
                    labels.append(folder)
    pixels = np.array(pixels)
    labels = np.array(labels)
    encoder = LabelBinarizer()
    labels = encoder.fit_transform(labels)
    print(labels)
    file = open('pix.data', 'wb')
    pickle.dump((pixels,labels), file)
    # close the file
    file.close()
    return

def load_data():
    file = open('pix.data', 'rb')
    (pixels, labels) = pickle.load(file)
    # close the file
    file.close()
    print(pixels.shape)
    print(labels.shape)
    return pixels, labels

save_data()
X,y = load_data()
X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=100)

print(X_train.shape)
print(y_train.shape)
print(X_test.shape)
print(y_test.shape)

#mo hinh fully connected VGG16
def get_model():
    model_vgg16_conv = VGG16(weights='imagenet', include_top=False, input_shape=(128, 128, 3))
    # Dong bang cac layer
    for layer in model_vgg16_conv.layers:
        layer.trainable = False
    # Them cac layer FC va Dropout

    x = Flatten(name='flatten')(model_vgg16_conv.output)
    x = Dense(512, activation='relu', name='fc1')(x)
    x = Dropout(0.5)(x)
    x = Dense(256, activation='relu', name='fc2')(x)
    x = Dropout(0.5)(x)
    x = Dense(7 , activation='softmax', name='predictions')(x)
    # Compile
    my_model = Model(inputs=model_vgg16_conv.input, outputs=x)
    my_model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return my_model
#het mo hinh VGG16

vggmodel = get_model()
vggmodel.summary()
filepath="weights-{epoch:02d}-{val_accuracy:.2f}.keras"
checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
callbacks_list = [checkpoint]

aug = ImageDataGenerator(rotation_range=20, zoom_range=0.1,
    rescale=1./255,
	width_shift_range=0.1,
    height_shift_range=0.1,
	horizontal_flip=True,
    brightness_range=[0.2,1.5], fill_mode="nearest")

aug_val = ImageDataGenerator(rescale=1./255)

vgghist=vggmodel.fit(aug.flow(X_train, y_train, batch_size=16),
                    epochs=50,
                    validation_data=aug_val.flow(X_test,y_test,batch_size=16),
                    callbacks=callbacks_list)

vggmodel.save("vggmodel.h5")

def plot_model_history(model_history, acc='accuracy', val_acc='val_accuracy'):
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    axs[0].plot(range(1, len(model_history.history[acc]) + 1), model_history.history[acc])
    axs[0].plot(range(1, len(model_history.history[val_acc]) + 1), model_history.history[val_acc])
    axs[0].set_title('Model Accuracy')
    axs[0].set_ylabel('Accuracy')
    axs[0].set_xlabel('Epoch')
    axs[0].set_xticks(np.arange(1, len(model_history.history[acc]) + 1), len(model_history.history[acc]) / 10)
    axs[0].legend(['train', 'val'], loc='best')
    axs[1].plot(range(1, len(model_history.history['loss']) + 1), model_history.history['loss'])
    axs[1].plot(range(1, len(model_history.history['val_loss']) + 1), model_history.history['val_loss'])
    axs[1].set_title('Model Loss')
    axs[1].set_ylabel('Loss')
    axs[1].set_xlabel('Epoch')
    axs[1].set_xticks(np.arange(1, len(model_history.history['loss']) + 1), len(model_history.history['loss']) / 10)
    axs[1].legend(['train', 'val'], loc='best')
    #plt.show()
    plt.savefig('roc.png')

plot_model_history(vgghist)
