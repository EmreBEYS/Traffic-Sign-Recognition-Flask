from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os

from predict import predict_traffic_sign

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "ppm"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


def allowed_file(filename):
    """
    Yüklenen dosyanın uzantısının izin verilen formatlardan biri olup olmadığını kontrol eder.
    """
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    image_path = None
    error_message = None

    if request.method == "POST":
        file = request.files.get("image")

        if file is None or file.filename == "":
            error_message = "Lütfen bir trafik levhası görseli seçiniz."

        elif not allowed_file(file.filename):
            error_message = "Sadece PNG, JPG, JPEG veya PPM formatında görsel yükleyebilirsiniz."

        else:
            filename = secure_filename(file.filename)
            save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)

            file.save(save_path)

            try:
                result = predict_traffic_sign(save_path)

                # HTML tarafında görselin düzgün görünmesi için başına / ekliyoruz.
                image_path = "/" + save_path

            except Exception as e:
                error_message = f"Tahmin işlemi sırasında hata oluştu: {e}"

    return render_template(
        "index.html",
        result=result,
        image_path=image_path,
        error_message=error_message
    )


if __name__ == "__main__":
    app.run(debug=True)