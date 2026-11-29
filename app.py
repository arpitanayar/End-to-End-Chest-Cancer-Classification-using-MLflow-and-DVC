
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from pathlib import Path
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "training" / "model.h5"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# Class names follow alphabetical directory order
CLASS_NAMES = ["adenocarcinoma", "normal"]

# Load existing trained model
model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Chest Cancer Classification Model Loaded Successfully!")


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def predict_image(image_path):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224),
        color_mode="rgb"
    )

    image_array = tf.keras.utils.img_to_array(image)

    image_array = image_array / 255.0

    image_array = np.expand_dims(image_array, axis=0)

    prediction = model.predict(image_array, verbose=0)

    predicted_index = int(np.argmax(prediction[0]))

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = float(prediction[0][predicted_index]) * 100

    return predicted_class, confidence


@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    confidence = None
    image_path = None
    error = None

    if request.method == "POST":

        if "file" not in request.files:
            error = "Please select an image."

        else:
            file = request.files["file"]

            if file.filename == "":
                error = "No image selected."

            elif not allowed_file(file.filename):
                error = "Only JPG, JPEG and PNG images are allowed."

            else:
                filename = secure_filename(file.filename)

                save_path = UPLOAD_FOLDER / filename

                file.save(save_path)

                try:
                    result, confidence = predict_image(save_path)

                    image_path = f"uploads/{filename}"

                except Exception as e:
                    error = f"Prediction failed: {str(e)}"

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        image_path=image_path,
        error=error
    )


@app.errorhandler(413)
def file_too_large(error):
    return "File too large. Maximum allowed size is 10 MB.", 413


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
