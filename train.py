import tensorflow as tf
from tensorflow.keras import layers, models

train_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=(150, 150),
    batch_size=32
)

test_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(150, 150),
    batch_size=32
)

class_names = train_data.class_names
print("Classes:", class_names)

train_data = train_data.prefetch(buffer_size=tf.data.AUTOTUNE)
test_data = test_data.prefetch(buffer_size=tf.data.AUTOTUNE)

model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(150, 150, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    validation_data=test_data,
    epochs=10
)

model.save("cat_dog_cnn_model.keras")
print("Model saved successfully!")