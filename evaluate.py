import tensorflow as tf
import os

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    os.path.join("data", "test"),
    image_size=(224, 224),
    batch_size=32,
    label_mode="categorical"
)

model = tf.keras.models.load_model("best_model.h5")
loss, acc = model.evaluate(test_ds)
print(f"Test Accuracy: {acc:.2f}")
