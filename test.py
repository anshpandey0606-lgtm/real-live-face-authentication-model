import tensorflow as tf
import numpy as np
from tensorflow.keras.utils import load_img, img_to_array

# Load trained model
model = tf.keras.models.load_model("face_authentication_model.keras")

# Image path (yahan apni image ka path do)
image_path = "06858.jpg"

# Load image
img = load_img(image_path, target_size=(224, 224))
img = img_to_array(img)
img = img / 255.0
img = np.expand_dims(img, axis=0)

# Prediction
prediction = model.predict(img)

classes = ["fake", "real"]
predicted_class = classes[np.argmax(prediction)]
confidence = np.max(prediction) * 100

print("\n==========================")
print("Prediction :", predicted_class)
print(f"Confidence : {confidence:.2f}%")
print("==========================")