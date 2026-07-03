import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------------- CONFIG ----------------
DATASET_DIR = "dataset"         
IMG_SIZE = (224, 224)
BATCH = 32
VAL_SPLIT = 0.2

EPOCHS_HEAD = 15
EPOCHS_FINE = 8

LR_HEAD = 1e-3
LR_FINE = 1e-5

UNFREEZE_LAST = 40  

# distributia tinta
TARGET_PCT = {"metal": 27, "hartie": 27, "plastic": 27, "unknown": 19}

OUT_H5 = "waste_sorter_tf210.h5"
OUT_SAVEDMODEL = "waste_sorter_tf210_savedmodel"
OUT_TFLITE = "waste_sorter_tf210_builtins.tflite"

tf.keras.backend.set_floatx("float32")

print("TensorFlow:", tf.__version__)
print("Dataset:", os.path.abspath(DATASET_DIR))
if not os.path.isdir(DATASET_DIR):
    raise FileNotFoundError(f"Missing dataset folder: {DATASET_DIR}")

# ------------- DATA -------------
# Augmentari antrenament
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=VAL_SPLIT,
    rotation_range=12,
    zoom_range=0.12,
    width_shift_range=0.08,
    height_shift_range=0.08,
    brightness_range=(0.8, 1.2),
    horizontal_flip=True,
    fill_mode="nearest",
)

# Validare
val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=VAL_SPLIT
)

train_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    subset="training",
    class_mode="categorical",
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH,
    subset="validation",
    class_mode="categorical",
    shuffle=False
)

num_classes = train_gen.num_classes
print("\n indici clasa :", train_gen.class_indices)
print("Nume clase :", num_classes)
if num_classes != 4:
    print("lipsa 4 clase ")

# ------------- Distributia claselor -------------
idx_to_class = {v: k for k, v in train_gen.class_indices.items()}
counts = np.bincount(train_gen.classes, minlength=num_classes).astype(np.float32)
total = float(np.sum(counts))
actual_share = counts / max(total, 1.0)

target_share = np.zeros(num_classes, dtype=np.float32)
for i in range(num_classes):
    name = idx_to_class[i]
    if name not in TARGET_PCT:
        raise RuntimeError(f"lipseste clasa tinta '{name}'")
    target_share[i] = TARGET_PCT[name] / 100.0

eps = 1e-8
raw_w = target_share / (actual_share + eps)
raw_w = raw_w / np.mean(raw_w)  
class_weight = {i: float(raw_w[i]) for i in range(num_classes)}

print("\n distributie:", {idx_to_class[i]: int(counts[i]) for i in range(num_classes)})
print("Actual:", {idx_to_class[i]: float(actual_share[i]) for i in range(num_classes)})
print("Tinta:", {idx_to_class[i]: float(target_share[i]) for i in range(num_classes)})
print("weight:", {idx_to_class[i]: class_weight[i] for i in range(num_classes)})

# ------------- MODEL -------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)
base_model.trainable = False

inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input")
x = base_model(inputs)  
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.4)(x)
outputs = layers.Dense(num_classes, activation="softmax", dtype="float32", name="probs")(x)

model = models.Model(inputs, outputs)
model.summary()

# ------------- oprire la overfitting -------------
early = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=3,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=1e-6
)

ckpt = tf.keras.callbacks.ModelCheckpoint(
    "best_ft.keras",
    monitor="val_accuracy",
    save_best_only=True,
    save_weights_only=False
)

# ------------- TRAIN -------------
print("\n=== TRAIN  ===")
model.compile(
    optimizer=optimizers.Adam(LR_HEAD),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_HEAD,
    callbacks=[early, reduce_lr, ckpt],
    class_weight=class_weight
)

# ------------- FINE-TUNE  -------------
print("\n=== FINE-TUNE ===")
base_model.trainable = True

# blocare layere
for layer in base_model.layers:
    layer.trainable = False

# deblocare ultimele N 
for layer in base_model.layers[-UNFREEZE_LAST:]:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
    else:
        layer.trainable = True

model.compile(
    optimizer=optimizers.Adam(LR_FINE),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_FINE,
    callbacks=[early, reduce_lr, ckpt],
    class_weight=class_weight
)

# best checkpoint
if os.path.isfile("best_ft.keras"):
    model = tf.keras.models.load_model("best_ft.keras")
    print("incarcat : best_ft.keras")

# ------------- SAVE -------------
print("\n=== SALVARE ===")
model.save(OUT_H5)
print(" H5:", OUT_H5)

tf.saved_model.save(model, OUT_SAVEDMODEL)
print("Model:", OUT_SAVEDMODEL)

# -------------TFLITE  -------------
print("\n=== CONVERSIE  TFLITE  ===")
converter = tf.lite.TFLiteConverter.from_saved_model(OUT_SAVEDMODEL)
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.optimizations = [] 
converter.inference_input_type = tf.float32
converter.inference_output_type = tf.float32

tflite_model = converter.convert()
with open(OUT_TFLITE, "wb") as f:
    f.write(tflite_model)

print("TFLite:", OUT_TFLITE)

