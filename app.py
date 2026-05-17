from flask import Flask, render_template, request, redirect, url_for, session
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)
app.secret_key = "plant_secret_key"

model = tf.keras.models.load_model("model/plant_model.h5")

class_names = ["Healthy", "Powdery", "Rust"]

# 🔐 Updated login
USERNAME = "priya"
PASSWORD = "20051"

@app.route("/", methods=["GET", "POST"])
def login():
    error = ""

    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username == USERNAME and password == PASSWORD:
            session["user"] = username
            return redirect(url_for("home"))
        else:
            error = "Invalid username or password"

    return render_template("login.html", error=error)


@app.route("/home", methods=["GET", "POST"])
def home():
    if "user" not in session:
        return redirect(url_for("login"))

    prediction = ""
    image_path = ""
    disease_info = ""
    tips = ""

    if request.method == "POST":
        file = request.files["image"]

        if file.filename != "":
            os.makedirs("static/uploads", exist_ok=True)

            image_path = os.path.join("static/uploads", file.filename)
            file.save(image_path)

            img = Image.open(image_path).convert("RGB")
            img = img.resize((128, 128))
            img = np.array(img) / 255.0
            img = np.expand_dims(img, axis=0)

            result = model.predict(img)
            prediction = class_names[np.argmax(result)]

            if prediction == "Healthy":
                disease_info = "Disease Name: No disease detected. The plant looks healthy."
                tips = """
• Water regularly but avoid overwatering
• Keep proper sunlight
• Check leaves weekly
• Remove dry leaves
"""

            elif prediction == "Rust":
                disease_info = "Disease Name: Rust Disease (brown/orange spots)"
                tips = """
• Remove infected leaves
• Avoid watering on leaves
• Maintain air circulation
• Use fungicide / neem oil
"""

            elif prediction == "Powdery":
                disease_info = "Disease Name: Powdery Mildew (white powder layer)"
                tips = """
• Keep plant in dry area
• Avoid overcrowding
• Reduce leaf moisture
• Use neem oil spray
"""

    return render_template(
        "index.html",
        prediction=prediction,
        image_path=image_path,
        disease_info=disease_info,
        tips=tips
    )


@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


if __name__ == "__main__":
    app.run(debug=True)