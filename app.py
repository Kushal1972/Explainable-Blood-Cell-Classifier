import os
import json
import numpy as np
from PIL import Image
from flask import Flask, render_template, request
import tensorflow as tf

app = Flask(__name__)

# Load model configuration
with open("website_config.json", "r") as f:
    config = json.load(f)

IMAGE_SIZE = config["image_size"]
CLASS_0 = config["class_index_0"]
CLASS_1 = config["class_index_1"]
THRESHOLD = config["threshold"]

# Load trained model
print("Loading trained model...")
model = tf.keras.models.load_model("website_model.keras")
print("Model loaded successfully!")

# Print model architecture for inspection
model.summary()

# Upload directory
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    image_array = np.array(image, dtype=np.float32)
    image_array = tf.keras.applications.resnet50.preprocess_input(image_array)

    return np.expand_dims(image_array, axis=0)


def predict_image(image_path):
    image_array = preprocess_image(image_path)

    prediction = model.predict(image_array, verbose=0)

    prediction = np.array(prediction).flatten()

    # Handle binary sigmoid output
    if len(prediction) == 1:
        score = float(prediction[0])

        if score >= THRESHOLD:
            predicted_class = CLASS_1
            confidence = score * 100
        else:
            predicted_class = CLASS_0
            confidence = (1 - score) * 100

    # Handle two-class output
    else:
        class_index = int(np.argmax(prediction))
        predicted_class = CLASS_0 if class_index == 0 else CLASS_1
        confidence = float(prediction[class_index]) * 100

    return predicted_class, confidence


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None
    image_path = None
    error = None

    if request.method == "POST":
        file = request.files.get("image")

        if not file or file.filename == "":
            error = "Please select an image."
        else:
            filename = file.filename
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

            file.save(image_path)

            try:
                result, confidence = predict_image(image_path)
            except Exception as e:
                error = f"Prediction failed: {str(e)}"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image_path=image_path,
        error=error
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)