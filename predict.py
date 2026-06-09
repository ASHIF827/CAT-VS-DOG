import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("cat_dog_cnn_model.keras")

img_path = r"C:\Users\mashi\OneDrive\Desktop\cat vs dog\sample.jpg"

img = tf.keras.utils.load_img(img_path, target_size=(150, 150))
img_array = tf.keras.utils.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)

if prediction[0][0] > 0.5:
    print("Prediction: Dog")
else:
    print("Prediction: Cat")