from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image

app = Flask(__name__)


model = tf.keras.models.load_model("best_model.keras")
print("MODEL INPUT SHAPE:", model.input_shape)


IMG_SIZE = (128 , 128) 
CLASS_NAMES = [
    "Apple Scab",
    "Healthy"
]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files["image"]

        img = Image.open(file).convert("RGB")
        img = img.resize(IMG_SIZE)

        img_array = np.array(img)
        img_array = img_array.astype("float32") / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        preds = model.predict(img_array)

        predicted_class = int(np.argmax(preds))
        confidence = float(np.max(preds))

        return jsonify({
             "class_name": CLASS_NAMES[predicted_class],
             "confidence": round(confidence * 100, 2)
        })


    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)}), 500



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)

