import base64
from io import BytesIO
import re
import unittest
from unittest.mock import patch

from PIL import Image

from app import app, MAX_FILE_BYTES


def picture(fmt="PNG", color="red", size=(40, 20), **options):
    stream = BytesIO()
    Image.new("RGB", size, color).save(stream, format=fmt, **options)
    return stream.getvalue()


def preview(response):
    match = re.search(r'src="data:image/png;base64,([^"]+)"', response.text)
    data = base64.b64decode(match.group(1), validate=True)
    image = Image.open(BytesIO(data))
    image.load()
    return image


class UploadTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
        mock = patch("app.classify", return_value={
            "class_name": "Dur", "class_id": 14, "confidence": 92.0,
            "calibrated": True, "top_three": [], "entropy_nats": 0.4,
            "normalized_entropy": 0.1,
        })
        self.classify = mock.start()
        self.addCleanup(mock.stop)

    def upload(self, content, name="photo.png", **kwargs):
        response = self.client.post("/", data={"image": (BytesIO(content), name)}, **kwargs)
        self.addCleanup(response.request.environ["wsgi.input"].close)
        return response

    def test_supported_formats_are_embedded_as_png(self):
        for fmt, ext in (("PNG", "png"), ("JPEG", "jpg"), ("JPEG", "JPEG"), ("PPM", "ppm")):
            with self.subTest(fmt=fmt, ext=ext):
                response = self.upload(picture(fmt, size=(720, 360)), "levha." + ext)
                self.assertEqual(response.status_code, 200)
                self.assertIn("Kalibre edilmiş güven", response.text)
                image = preview(response)
                self.assertEqual((image.format, image.size), ("PNG", (360, 180)))
                self.assertNotIn("static/uploads", response.text)
                self.assertIn("no-store", response.headers["Cache-Control"])
                self.assertIn("img-src data:", response.headers["Content-Security-Policy"])

    def test_repeated_name_and_no_public_upload_route(self):
        first = self.upload(picture(color="red"))
        second = self.upload(picture(color="blue"))
        self.assertEqual(preview(first).getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(preview(second).getpixel((0, 0)), (0, 0, 255))
        self.assertEqual(self.client.get("/static/uploads/photo.png").status_code, 404)
        self.assertEqual(self.client.get("/static/uploads/00000.ppm").status_code, 404)

    def test_reject_invalid_files_before_prediction(self):
        cases = [
            (b"", "x.png", 400), (b"invalid", "x.jpg", 400),
            (picture()[:35], "x.png", 400), (picture(), "x.jpg", 415),
            (picture(), "x.gif", 415), (picture(), "", 400),
            (b"x" * (MAX_FILE_BYTES + 1), "x.png", 413),
            (b"x" * (MAX_FILE_BYTES + 100000), "x.png", 413),
        ]
        for content, name, status in cases:
            with self.subTest(name=name, length=len(content)):
                response = self.upload(content, name)
                self.assertEqual(response.status_code, status)
                self.assertIn('role="alert"', response.text)
        self.classify.assert_not_called()

    def test_dimensions_checked_before_decode(self):
        with patch("app.MAX_PIXELS", 799):
            self.assertEqual(self.upload(picture()).status_code, 413)
        self.classify.assert_not_called()

    def test_exif_rotation_and_metadata_removal(self):
        exif = Image.Exif()
        exif[274] = 6
        response = self.upload(picture("JPEG", exif=exif), "x.jpg")
        self.assertEqual(preview(response).size, (20, 40))
        self.assertFalse(preview(response).getexif())
        self.assertEqual(self.classify.call_args.args[0].size, (20, 40))

    def test_missing_multiple_or_cross_site(self):
        self.assertEqual(self.client.post("/", content_type="multipart/form-data").status_code, 400)
        files = [(BytesIO(picture()), "x.png") for _ in range(2)]
        self.assertEqual(self.client.post("/", data={"image": files}).status_code, 413)
        self.assertEqual(self.upload(picture(), headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
        self.classify.assert_not_called()

    def test_failure_does_not_disclose_internal_message(self):
        self.classify.side_effect = RuntimeError("private model path")
        with self.assertLogs(app.logger, level="ERROR"):
            response = self.upload(picture())
        self.assertEqual(response.status_code, 503)
        self.assertIn('role="alert"', response.text)
        self.assertNotIn("private model path", response.text)
