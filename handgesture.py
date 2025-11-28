
# STEP 1: CONNECT GOOGLE DRIVE
from google.colab import drive
drive.mount('/content/drive')

# STEP 2: UNZIP YOUR HAND GESTURE DATASET
# (Your file: Hand_Gesture.zip)
zip_path = "/content/drive/MyDrive/Hand_Gesture.zip"  # <-- your file
extract_path = "/content/hand_gesture_dataset"

!unzip -q "{zip_path}" -d "{extract_path}"

# STEP 3: IMPORT REQUIRED LIBRARIES
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import matplotlib.pyplot as plt
import numpy as np
import os

# STEP 4: SET DATA PATHS AND PARAMETERS
data_dir = extract_path
img_size = 128
batch_size = 32

# STEP 5: DATA AUGMENTATION + TRAIN/TEST GENERATORS
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True
)

train_gen = train_datagen.flow_from_directory(
    data_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    subset="training"
)

val_gen = train_datagen.flow_from_directory(
    data_dir,
    target_size=(img_size, img_size),
    batch_size=batch_size,
    class_mode="categorical",
    subset="validation"
)

num_classes = len(train_gen.class_indices)
print("Number of gesture classes:", num_classes)

# STEP 6: BUILD CNN MODEL
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# STEP 7: TRAIN THE MODEL
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)

# STEP 8: PLOT ACCURACY AND LOSS
plt.figure(figsize=(12,5))

# Accuracy
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Val"])

# Loss
plt.subplot(1,2,2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Val"])

plt.show()

# STEP 9: TEST MODEL WITH ANY SINGLE IMAGE
# (UPLOAD IMAGE MANUALLY)
from google.colab import files
from tensorflow.keras.preprocessing import image

uploaded = files.upload()

for fname in uploaded.keys():
    img = image.load_img(fname, target_size=(img_size, img_size))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    
    label_map = train_gen.class_indices
    label_map = dict((v,k) for k,v in label_map.items())

    print("Predicted gesture:", label_map[class_idx])

    plt.imshow(image.load_img(fname))
    plt.title("Prediction: " + label_map[class_idx])
    plt.axis("off")
