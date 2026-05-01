from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load model once
model = load_model('mobilenetv2_ecocycle.h5')

class_names = ['repair', 'reuse', 'recycle']  # adjust if yours is different

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    preds = model.predict(img_array)
    pred_idx = np.argmax(preds[0])
    pred_label = class_names[pred_idx]
    confidence = float(np.max(preds[0]))

    return pred_label, confidence