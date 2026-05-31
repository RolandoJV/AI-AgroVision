import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =========================
# VERIFICAR RUTAS
# =========================
train_path = "dataset/train"
validation_path = "dataset/validation"

for path in [train_path, validation_path]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"No se encontró la carpeta: {path}")

# =========================
# PREPROCESAMIENTO + AUGMENTATION
# =========================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    horizontal_flip=True,
    zoom_range=0.1
)

validation_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

validation_generator = validation_datagen.flow_from_directory(
    validation_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

# =========================
# MODELO BASE (transfer learning)
# =========================
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

# =========================
# MODELO FINAL
# =========================
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')
])

# =========================
# COMPILAR
# =========================
model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# CALLBACKS
# =========================
callbacks = [
    EarlyStopping(patience=3, restore_best_weights=True, verbose=1),
    ModelCheckpoint("best_model.keras", save_best_only=True, verbose=1)
]

# =========================
# ENTRENAMIENTO
# =========================
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=15,          # EarlyStopping detiene antes si no mejora
    callbacks=callbacks
)

# =========================
# GUARDAR MODELO FINAL
# =========================
model.save("plant_disease_model.keras")
print("\nModelo guardado: plant_disease_model.keras")
print(f"Clases detectadas: {train_generator.class_indices}")