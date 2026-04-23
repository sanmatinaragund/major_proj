import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

# Load dataset
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "dataset",
    image_size=(224, 224),
    batch_size=16
)

class_names = dataset.class_names
print("Classes:", class_names)

# Normalize
dataset = dataset.map(lambda x, y: (x/255.0, y))

# Data augmentation
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# Load pretrained MobileNet
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model (IMPORTANT)
base_model.trainable = False

# Build model
model = models.Sequential([
    data_augmentation,
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(class_names), activation='softmax')
])

# Compile
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train
model.fit(dataset, epochs=5)

# Save model
model.save("activity_model.h5")

print("Model trained with MobileNet!")
# import tensorflow as tf
# from tensorflow.keras import layers, models

# # Load dataset
# dataset = tf.keras.preprocessing.image_dataset_from_directory(
#     "../dataset",
#     image_size=(224, 224),
#     batch_size=32
# )

# class_names = dataset.class_names
# print("Classes:", class_names)

# # Normalize data
# dataset = dataset.map(lambda x, y: (x / 255.0, y))

# # Data augmentation 
# data_augmentation = tf.keras.Sequential([
#     layers.RandomFlip("horizontal"),
#     layers.RandomRotation(0.1),
#     layers.RandomZoom(0.1),
# ])

# # Build model
# model = models.Sequential([
#     data_augmentation,

#     layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
#     layers.MaxPooling2D(),

#     layers.Conv2D(64, (3,3), activation='relu'),
#     layers.MaxPooling2D(),

#     layers.Conv2D(128, (3,3), activation='relu'),
#     layers.MaxPooling2D(),

#     layers.Flatten(),
#     layers.Dense(128, activation='relu'),
#     layers.Dense(len(class_names), activation='softmax')
# ])

# # Compile
# model.compile(
#     optimizer='adam',
#     loss='sparse_categorical_crossentropy',
#     metrics=['accuracy']
# )

# # Train
# model.fit(dataset, epochs=5)

# # Save model
# model.save("activity_model.h5")

# print("Model trained and saved!")