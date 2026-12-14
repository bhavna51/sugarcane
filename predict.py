import numpy as np
import pickle
from keras.preprocessing import image

# Load pickle model
with open("sugarcane_leaf_disease_model.pkl", "rb") as f:
    model = pickle.load(f)

classes = ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]

img_path = "images/healthy leaf.jpeg"  # example
img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img).reshape(1, -1) / 255.0

pred = model.predict(img_array)
pred_class = classes[pred[0]]

print("Predicted Class:", pred_class)
