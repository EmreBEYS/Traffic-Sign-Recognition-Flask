import base64
import struct
from io import BytesIO

from flask import Flask, Request, render_template, request
from PIL import Image, ImageOps
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge, UnsupportedMediaType


class UploadRequest(Request):
    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        # MAX_CONTENT_LENGTH bounds the entire request before multipart parsing.
        return BytesIO()


# This page uses inline CSS and a generated PNG. Never expose old static/uploads.
app = Flask(__name__, static_folder=None)
app.request_class = UploadRequest
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 12_000_000
FORMATS = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "ppm": "PPM"}
app.config.update(
    MAX_CONTENT_LENGTH=MAX_FILE_BYTES + 64 * 1024,  # multipart envelope
    MAX_FORM_MEMORY_SIZE=128 * 1024,
    MAX_FORM_PARTS=1,
)


@app.after_request
def response_headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; img-src data:; style-src 'unsafe-inline'; "
        "form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
    )
    return response


@app.errorhandler(400)
@app.errorhandler(413)
@app.errorhandler(415)
def upload_error(error):
    messages = {
        400: "Tek bir geçerli, sabit görüntü seçin. Dosya boş veya bozuk olabilir.",
        413: "Tek bir görsel yükleyin. Dosya en fazla 5 MiB ve 12 megapiksel olabilir.",
        415: "PNG, JPG, JPEG veya PPM seçin. Dosya uzantısı içeriğiyle eşleşmelidir.",
    }
    return render_template("index.html", error_message=messages[error.code]), error.code


def decode_upload(file):
    if not file or not file.filename:
        raise BadRequest()
    extension = file.filename.rpartition(".")[2].lower()
    if "." not in file.filename or extension not in FORMATS:
        raise UnsupportedMediaType()
    data = file.stream.read(MAX_FILE_BYTES + 1)
    if not data:
        raise BadRequest()
    if len(data) > MAX_FILE_BYTES:
        raise RequestEntityTooLarge()

    expected = FORMATS[extension]
    if expected == "PPM" and data[:2] not in (b"P3", b"P6"):
        raise UnsupportedMediaType()
    try:
        formats = ("PNG", "JPEG", "PPM")
        with Image.open(BytesIO(data), formats=formats) as source:
            if source.format != expected:
                raise UnsupportedMediaType()
            if source.width * source.height > MAX_PIXELS:
                raise RequestEntityTooLarge()
            if getattr(source, "is_animated", False):
                raise BadRequest()
            source.verify()
        # Reopen after verify() and force decoding before prediction.
        with Image.open(BytesIO(data), formats=formats) as source:
            source.load()
            ImageOps.exif_transpose(source, in_place=True)
            rgb = source.convert("RGB")
            rgb.info.clear()
            return rgb
    except Image.DecompressionBombError as exc:
        raise RequestEntityTooLarge() from exc
    except (OSError, ValueError, SyntaxError, OverflowError, IndexError, struct.error, ZeroDivisionError) as exc:
        raise BadRequest() from exc


def preview_url(image):
    image.thumbnail((360, 360), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def classify(image):
    # Allow form rendering and input validation without loading TensorFlow.
    from predict import predict_rgb
    return predict_rgb(image)


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        return render_template("index.html", error_message="Lütfen bu sayfadaki formu kullanın."), 403
    if request.mimetype != "multipart/form-data":
        raise UnsupportedMediaType()
    if len(request.files.getlist("image")) != 1:
        raise BadRequest()
    with decode_upload(request.files["image"]) as image:
        try:
            result = classify(image)
            preview = preview_url(image)
        except Exception:
            app.logger.exception("Image prediction failed")
            return render_template(
                "index.html", error_message="Tahmin yapılamadı. Lütfen daha sonra tekrar deneyin."
            ), 503
    return render_template("index.html", result=result, image_path=preview)


if __name__ == "__main__":
    app.run(debug=False)
