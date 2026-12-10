import unittest
from unittest.mock import MagicMock, patch

import requests

import app


DRIVE_DOWNLOAD = "https://drive.google.com/uc?export=download&id=example-document"
DOCS_EXPORT = "https://docs.google.com/document/d/example-document/export?format=pdf"


def response_with_content(content):
    response = MagicMock()
    response.__enter__.return_value = response
    response.headers = {}
    response.iter_content.return_value = [content]
    return response


def missing_response():
    response = requests.Response()
    response.status_code = 404
    return requests.exceptions.HTTPError(response=response)


class ResumeDownloadTests(unittest.TestCase):
    def test_retries_transient_tls_eof(self):
        error = requests.exceptions.SSLError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF")
        with patch.object(app.requests, "get", side_effect=[error, response_with_content(b"resume")]) as get:
            with patch.object(app.time, "sleep") as pause:
                self.assertEqual(app.download(DRIVE_DOWNLOAD), b"resume")
        self.assertEqual(get.call_count, 2)
        pause.assert_called_once()

    def test_google_throttle_backs_off_longer_than_a_second(self):
        error = requests.exceptions.SSLError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF")
        app._google_cooldown_until, app._google_cooldown_step = 0.0, 0
        with patch.object(app.requests, "get", side_effect=[error, response_with_content(b"resume")]):
            with patch.object(app.time, "sleep") as pause:
                app.download(DRIVE_DOWNLOAD)
        self.assertGreaterEqual(pause.call_args.args[0], app.GOOGLE_COOLDOWN_BASE - 0.5)

    def test_transient_failures_are_retried_in_a_second_pass(self):
        calls = {}

        def fake(phone, link, *args):
            calls[phone] = calls.get(phone, 0) + 1
            error = "TLS error from drive.google.com: UNEXPECTED_EOF_WHILE_READING (after 4 attempts)"
            ok = phone == "1" and calls[phone] > 1
            row = {"error_stage": "" if ok else "download", "error": "" if ok else error}
            if phone == "2":
                row = {"error_stage": "download", "error": "HTTP 404"}
            return app.Processed(row=row, text="", result=None, match_rows=[], project_result=None,
                                 profiles=[], profile_search=None)

        with patch.object(app, "process_resume", side_effect=fake), patch.object(app.time, "sleep"):
            out = app.run_batch([("1", "a"), ("2", "b")], detector=None)
        self.assertEqual(calls, {"1": 2, "2": 1})      # 404 is permanent: not retried
        self.assertEqual(out[0].row["error"], "")

    def test_certificate_error_preserves_the_reason_without_retrying(self):
        request = requests.Request("GET", "https://drive.usercontent.google.com/download?id=private-id").prepare()
        error = requests.exceptions.SSLError(
            "request details " * 30 + "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed",
            request=request,
        )
        expected = r"^TLS error from drive\.usercontent\.google\.com: CERTIFICATE_VERIFY_FAILED$"
        with patch.object(app.requests, "get", side_effect=error) as get:
            with self.assertRaisesRegex(app.ResumeError, expected):
                app.download(DRIVE_DOWNLOAD)
        get.assert_called_once()

    def test_drive_404_falls_back_to_native_google_docs_export(self):
        with patch.object(app.requests, "get", side_effect=[missing_response(), response_with_content(b"%PDF-")]) as get:
            self.assertEqual(app.download(DRIVE_DOWNLOAD), b"%PDF-")
        self.assertEqual([call.args[0] for call in get.call_args_list], [DRIVE_DOWNLOAD, DOCS_EXPORT])

    def test_missing_document_preserves_drive_404_and_ends_the_download(self):
        with patch.object(app.requests, "get", side_effect=[missing_response(), missing_response()]) as get:
            with self.assertRaisesRegex(app.ResumeError, "^HTTP 404$"):
                app.download(DRIVE_DOWNLOAD)
        self.assertEqual(get.call_count, 2)


class PhoneWarningTests(unittest.TestCase):
    def test_valid_indian_mobile_numbers_have_no_warning(self):
        for phone in ("9876543210", "95101 03408", "+91 98765 43210", "919876543210", "09876543210", "08722540626"):
            self.assertEqual(app.phone_warning(phone), "", phone)

    def test_wrong_length_and_missing_numbers_are_flagged(self):
        self.assertEqual(app.phone_warning("940525530"), "phone:unexpected_length(9 digits)")
        self.assertEqual(app.phone_warning("98765432101234"), "phone:unexpected_length(14 digits)")
        self.assertEqual(app.phone_warning(""), "phone:missing")

    def test_warning_reaches_the_row_even_when_the_resume_cannot_be_read(self):
        row = app.process_resume("940525530", "", app.SectionDetector()).row
        self.assertIn("phone:unexpected_length(9 digits)", row["warnings"])
        self.assertEqual(row["phone"], "940525530")     # never rewritten
