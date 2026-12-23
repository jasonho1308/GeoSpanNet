"""Offline tests of the demo's reference picker API and GeoRef inference."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import unittest
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from geospannet import demo, demo_images


GEOREF = "georef/GeoRef-Contrastive"
BASELINE = "georef/Ranker-no_geo"
NEURAL = "test/neural"


class TestBundledModels(unittest.TestCase):
    def test_standalone_weights_load_without_dataset(self):
        engine = demo.DemoEngine(device_str="cpu")
        self.addCleanup(engine._uploads.cleanup)
        self.assertEqual(engine.videos, {})
        self.assertEqual(set(engine.models), {GEOREF, BASELINE, "weights/M4_text2geo_seed42"})
        ranker, helpers = engine._ensure_georef_ranker()
        self.assertIsNotNone(ranker)
        self.assertIn("base_features", helpers)
        self.assertIs(engine._ensure_georef_ranker()[0], ranker)
        model, info = engine._get_model("weights/M4_text2geo_seed42")
        self.assertFalse(model.training)
        self.assertNotIn("mIoU", info["label"])


class TestReferenceInference(unittest.TestCase):
    def setUp(self) -> None:
        # Exercise the production contrastive curve and proposal feature helpers
        # with synthetic cached frames and a fixed, tied proposal ranker.
        from geospannet.ranker import compute_georef_curves, standardize, curve_features

        engine = demo.DemoEngine.__new__(demo.DemoEngine)
        engine.device = torch.device("cpu")
        engine._lock = threading.Lock()
        engine.videos = {"video": {}}
        frames = torch.tensor([[1.0, 0.0]] * 6 + [[0.0, 1.0]] * 6)
        engine._bundle_cache = {
            "video": {
                "fps": 1.0,
                "v_clip": frames,
                "v_geo": frames,
                "queries": [{
                    "query": "Beach",
                    "q_clip": torch.tensor([1.0, 0.0]),
                    "t_start": 0.0,
                    "t_end": 6.0,
                }],
            }
        }
        engine.georef_index = {
            ("video", "beach"): {"embs": torch.tensor([[1.0, 0.0]])}
        }
        engine._text_cache = {"another beach": torch.tensor([1.0, 0.0])}
        engine.models = {
            key: {"mode": mode, "label": key, "threshold": 0.35, "presence_threshold": 0.0}
            for key, mode in (
                (GEOREF, "GEOREF_CONTRASTIVE"),
                (BASELINE, "RANKER_NO_GEO"),
                (NEURAL, "M4_text2geo"),
            )
        }
        engine._no_geo_ranker = object()
        self.compute_curves = Mock(wraps=compute_georef_curves)
        engine._ranker_helpers = {
            "base_features": lambda item: ([(0, 6, 0.5), (6, 12, 0.5)], np.zeros((2, 1))),
            "predict": lambda ranker, features: np.array([0.5, 0.5]),
            "compute_georef_curves": self.compute_curves,
            "standardize": standardize,
            "curve_features": curve_features,
        }

        self.photos = [Image.new("RGB", (4, 4), color) for color in ("blue", "white")]

        def preprocess(image):
            self.assertTrue(engine._lock.locked())
            self.assertTrue(torch.is_inference_mode_enabled())
            return torch.zeros(3, 4, 4)

        def encode_image(batch):
            self.assertTrue(engine._lock.locked())
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(tuple(batch.shape), (2, 3, 4, 4))
            return torch.tensor([[0.0, 3.0], [0.0, 5.0]], dtype=torch.float16)

        engine._clip_preprocess = Mock(side_effect=preprocess)
        engine._clip_model = SimpleNamespace(encode_image=Mock(side_effect=encode_image))
        zeros = torch.zeros((1, 12))
        neural = Mock(return_value={
            "logits": zeros, "presence_logit": torch.ones(1),
            "s_sem": zeros, "s_geo": zeros, "alpha": zeros,
        })
        engine._get_model = Mock(return_value=(neural, engine.models[NEURAL]))
        self.engine = engine

    def test_rankers_never_claim_presence_or_hide_ranked_windows(self):
        results = self.engine.run_query('video', 'Beach', [GEOREF, BASELINE, NEURAL],
                                        custom_pthr=1.0, custom_threshold=1.0)['results']
        geo, baseline, neural = results
        for row in (geo, baseline):
            self.assertTrue(row['ranking_only'])
            self.assertTrue(row['spans'])
            self.assertEqual(row['spans'], row['raw_top_spans'])
            for field in ('threshold', 'presence_threshold', 'presence_prob', 'predicted_present'):
                self.assertIsNone(row[field])
        self.assertFalse(neural['ranking_only'])
        self.assertIs(neural['predicted_present'], False)
        self.assertIsNotNone(neural['presence_prob'])
        self.assertEqual(neural['spans'], [])

    def run_models(self, *, query="Beach", models=None, references=None):
        response = self.engine.run_query(
            "video", query, models if models is not None else [GEOREF, BASELINE, NEURAL],
            reference_ids=references,
        )
        return {result["model_key"]: result for result in response["results"]}

    @patch("geospannet.demo.selected_images")
    def test_selected_photos_override_cache_and_change_only_georef(self, retrieve):
        retrieve.return_value = self.photos, "google_images"
        initial = self.run_models()
        self.assertEqual(initial[GEOREF]["reference_source"], "cached_wikimedia")
        self.assertEqual(initial[GEOREF]["reference_count"], 1)
        self.assertEqual(initial[GEOREF]["raw_top_spans"][0]["t_start"], 0.0)
        retrieve.assert_not_called()
        self.engine._clip_model.encode_image.assert_not_called()

        # Even a client requesting only comparison models gets GeoRef when
        # selecting photos. They must affect the real fusion, not just metadata.
        selected = self.run_models(models=[BASELINE, NEURAL], references=["one", "two"])
        retrieve.assert_called_once_with("Beach", ["one", "two"])
        self.engine._clip_model.encode_image.assert_called_once()
        self.assertEqual(self.engine._clip_preprocess.call_count, 2)
        for call, image in zip(self.engine._clip_preprocess.call_args_list, self.photos):
            self.assertIs(call.args[0], image)
        embs = self.compute_curves.call_args.args[1]
        self.assertEqual(embs.dtype, torch.float32)
        self.assertEqual(embs.device.type, "cpu")
        torch.testing.assert_close(embs, torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
        self.assertEqual(selected[GEOREF]["reference_source"], "google_images")
        self.assertEqual(selected[GEOREF]["reference_count"], 2)
        self.assertEqual(selected[GEOREF]["raw_top_spans"][0]["t_start"], 6.0)
        for key in (BASELINE, NEURAL):
            self.assertEqual(selected[key], initial[key])
            self.assertEqual(selected[key]["reference_source"], "none")
            self.assertEqual(selected[key]["reference_count"], 0)
        # A later text-only request must still use the original preset cache.
        self.assertEqual(self.run_models(references=[]), initial)
        self.engine._clip_model.encode_image.assert_called_once()

    @patch("geospannet.demo.selected_images")
    def test_custom_prompt_has_no_photos_until_selected(self, retrieve):
        retrieve.return_value = self.photos, "google_images"
        result = self.run_models(query="another beach", models=[GEOREF])[GEOREF]
        self.assertEqual((result["reference_source"], result["reference_count"]), ("none", 0))
        retrieve.return_value = self.photos, "local_photos"
        result = self.run_models(
            query="another beach", models=[GEOREF], references=["one", "two"]
        )[GEOREF]
        self.assertEqual((result["reference_source"], result["reference_count"]), ("local_photos", 2))
        retrieve.assert_called_once_with("another beach", ["one", "two"])

    @patch("geospannet.demo.selected_images", side_effect=ValueError("Stale selection"))
    def test_stale_selection_raises_instead_of_falling_back(self, retrieve):
        with self.assertRaisesRegex(ValueError, "Stale selection"):
            self.run_models(references=["expired"])
        self.engine._clip_model.encode_image.assert_not_called()

    @patch("geospannet.demo.selected_images")
    def test_ranker_unavailable_is_an_explicit_failure(self, retrieve):
        retrieve.return_value = self.photos, "google_images"
        with patch.object(self.engine, "_ensure_georef_ranker", return_value=(None, None)):
            with self.assertRaisesRegex(RuntimeError, "ranker is unavailable"):
                self.run_models(models=[GEOREF], references=["one", "two"])


class TestReferenceAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = Mock()
        self.engine.run_query.return_value = {"results": []}
        self.handler_type = demo.make_handler(self.engine)

    def post(self, path, body, *, raw=None, **headers):
        # Call the actual request handler without opening a socket or using a
        # browser, real provider, or loaded checkpoint.
        handler = object.__new__(self.handler_type)
        handler.client_address = ("127.0.0.1", 12345)
        handler.path = path
        payload = raw if raw is not None else json.dumps(body).encode("utf-8")
        handler.rfile = io.BytesIO(payload)
        handler.headers = Message()
        for name, value in {
            "Host": "localhost:7860",
            "Content-Type": "application/json",
            "Content-Length": str(len(payload)),
            **headers,
        }.items():
            handler.headers[name] = value
        handler._send_json = Mock()
        handler.do_POST()
        handler._send_json.assert_called_once()
        args, kwargs = handler._send_json.call_args
        return kwargs.get("code", 200), args[0]

    @patch("geospannet.demo.search_images")
    def test_search_contract_and_provider_failure(self, search):
        photos = [{"id": "opaque", "title": "Beach", "thumbnail": "data:image/jpeg;base64,abc"}]
        search.return_value = photos
        status, response = self.post(
            "/api/images", {"query": " Beach "}, Origin="http://localhost:7860"
        )
        self.assertEqual((status, response), (200, {"images": photos}))
        search.assert_called_once_with("Beach")
        search.side_effect = RuntimeError("Image provider unavailable")
        status, response = self.post("/api/images", {"query": "Beach"})
        self.assertEqual(status, 502)
        self.assertIn("provider unavailable", response["error"])
        self.engine.run_query.assert_not_called()

    @patch("geospannet.demo.search_images")
    def test_invalid_search_requests_never_reach_provider(self, search):
        cases = [
            ({"query": "Beach"}, {"Host": "evil.example", "Origin": "http://evil.example"}, 403),
            ({"query": "Beach"}, {"Origin": "https://localhost:7860", "X-Forwarded-Proto": "https"}, 403),
            ({"query": "Beach"}, {"Origin": "http://evil.example"}, 403),
            ({"query": "Beach"}, {"Sec-Fetch-Site": "same-site"}, 403),
            ({"query": "Beach"}, {"Content-Type": "text/plain"}, 415),
            ({"query": "Beach"}, {"Content-Length": str(demo.MAX_JSON_BYTES + 1)}, 413),
            ({}, {}, 400),
            ({"query": "  "}, {}, 400),
            ({"query": ["Beach"]}, {}, 400),
            ({"query": "a" * (demo.MAX_IMAGE_QUERY_LENGTH + 1)}, {}, 400),
            ([], {}, 400),
        ]
        for body, headers, expected in cases:
            with self.subTest(body=body, headers=headers):
                status, response = self.post("/api/images", body, **headers)
                self.assertEqual(status, expected)
                self.assertIn("error", response)
        self.assertEqual(self.post("/api/images", None, raw=b"{")[0], 400)
        search.assert_not_called()

    def test_query_passes_optional_reference_ids(self):
        body = {"video_id": "video", "query": "Beach", "models": [BASELINE]}
        self.assertEqual(self.post("/api/query", body)[0], 200)
        self.assertEqual(self.engine.run_query.call_args.kwargs["reference_ids"], [])
        self.assertEqual(self.post("/api/query", {**body, "reference_ids": ["one", "two"]})[0], 200)
        self.assertEqual(self.engine.run_query.call_args.kwargs["reference_ids"], ["one", "two"])
        self.engine.run_query.side_effect = ValueError("Selected images expired")
        status, response = self.post("/api/query", {**body, "reference_ids": ["one"]})
        self.assertEqual(status, 400)
        self.assertIn("expired", response["error"])

    def test_invalid_or_cross_origin_query_is_rejected(self):
        body = {"video_id": "video", "query": "Beach", "models": [GEOREF]}
        for ids in (None, "one", [1], [""], ["one", "one"], ["a" * 257], list(map(str, range(9)))):
            with self.subTest(ids=ids):
                self.assertEqual(self.post("/api/query", {**body, "reference_ids": ids})[0], 400)
        self.assertEqual(self.post("/api/query", body, Origin="http://evil.example")[0], 403)
        self.engine.run_query.assert_not_called()

    def test_local_photos_are_query_bound_and_validated(self):
        def photo(color):
            buf = io.BytesIO()
            Image.new("RGB", (800, 600), color).save(buf, "PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")

        body = {"query": "Beach", "photos": [photo("blue"), photo("white")]}
        with patch.object(demo_images, "_cache", demo_images.OrderedDict()):
            status, response = self.post("/api/references", body, Origin="http://localhost:7860")
            self.assertEqual(status, 200)
            rows = response["images"]
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(row["source"] == "local_photos" for row in rows))
            ids = [row["id"] for row in rows]
            photos, source = demo_images.selected_images("Beach", ids)
            self.assertEqual(source, "local_photos")
            self.assertTrue(all(im.size == (448, 336) for im in photos))
            with self.assertRaises(ValueError):
                demo_images.selected_images("Different beach", ids)
            for invalid in (["https://example.com/image.jpg"], ["bad"], [], [body["photos"][0]] * 9):
                self.assertEqual(self.post("/api/references", {**body, "photos": invalid})[0], 400)
            self.assertEqual(self.post("/api/references", body, Origin="http://evil.example")[0], 403)
            self.assertEqual(self.post("/api/references", body, Host="evil.example")[0], 403)
            self.assertEqual(self.post("/api/references", body,
                                       **{"Content-Length": str(demo.MAX_PHOTO_JSON_BYTES + 1)})[0], 413)
            # Invalid batches leave the previous complete selection usable.
            self.assertEqual(demo_images.selected_images("Beach", ids)[1], "local_photos")
            with patch.object(demo_images, "MAX_PHOTO_PIXELS", 100):
                self.assertEqual(self.post("/api/references", body)[0], 400)
            google = demo_images._thumbnails("GEOSPAN:" + json.dumps(["Beach", photo("green")]))
            demo_images._remember("Beach", "google_images", google)
            _, source = demo_images.selected_images("Beach", [ids[0], google[0]["id"]])
            self.assertEqual(source, "mixed")

    def test_raw_upload_is_staged_and_internal_paths_are_omitted(self):
        payload = b"video" * (300 * 1024)
        with tempfile.TemporaryDirectory() as temp:
            self.engine._uploads = SimpleNamespace(name=temp)

            def ingest(*, filename, staged_path):
                self.assertEqual(filename, "clip.mp4")
                self.assertEqual(staged_path.read_bytes(), payload)
                return {"video_id": "upload", "pt_path": "/private/features.pt", "local_mp4": str(staged_path)}

            self.engine.ingest_uploaded_mp4.side_effect = ingest
            status, response = self.post("/api/upload?filename=folder%2Fclip.mp4", None,
                                         raw=payload, **{"Content-Type": "video/mp4"})
            self.assertEqual((status, response), (200, {"video": {"video_id": "upload"}}))
            self.assertFalse(list(Path(temp).iterdir()))
            self.assertEqual(self.post("/api/upload", None, raw=payload, Origin="http://evil.example",
                                       **{"Content-Type": "video/mp4"})[0], 403)
            self.assertEqual(self.post("/api/upload", None, raw=payload,
                                       **{"Content-Type": "video/mp4",
                                          "Content-Length": str(len(payload) + 1)})[0], 400)
            self.engine.ingest_uploaded_mp4.assert_called_once()
            self.assertFalse(list(Path(temp).iterdir()))


class TestUploadIntegrity(unittest.TestCase):
    def test_bad_frames_recomputed_before_caching(self):
        engine = demo.DemoEngine.__new__(demo.DemoEngine)
        engine._lock = threading.Lock()
        engine._clip_model = Mock()
        engine._clip_preprocess = engine._clip_tokenizer = None
        engine._geoclip_model = Mock()
        engine._bundle_cache = {}
        engine.videos = {}
        engine.device = torch.device('mps')
        def extract(**kwargs):
            frames = torch.ones(7, 512)
            if kwargs['device'].type != 'cpu':
                frames[:3] = float('nan')
            return dict(duration=kwargs['video_record']['duration'], v_clip=frames, v_geo=torch.ones_like(frames))
        with tempfile.TemporaryDirectory() as temp, patch.object(demo, 'upload_duration', return_value=13), \
                patch.object(demo, 'decode_uploaded_frames', return_value=[Path('frame.jpg')]), \
                patch.object(demo, 'encode_video_and_queries', side_effect=extract):
            engine._uploads = SimpleNamespace(name=temp)
            staged = Path(temp) / 'staged.mp4'
            staged.write_bytes(b'test')
            result = engine.ingest_uploaded_mp4('test.mp4', staged)
            saved = torch.load(result['pt_path'], map_location='cpu', weights_only=True)
            self.assertTrue(torch.equal(saved['v_clip'], torch.ones(7, 512)))
            engine.device = torch.device('cpu')
            with patch.object(demo, 'encode_video_and_queries', return_value={'v_clip':torch.full((7,512),float('nan')), 'v_geo':torch.ones(7,512)}):
                with self.assertRaises(ValueError):
                    staged.write_bytes(b'test')
                    engine.ingest_uploaded_mp4('broken.mp4', staged)
            self.assertEqual(len(engine.videos), 1)

    def test_nonfinite_response_becomes_valid_json_error(self):
        handler = object.__new__(demo.make_handler(Mock()))
        handler.wfile = io.BytesIO()
        handler.send_response = Mock()
        handler.send_header = handler.end_headers = Mock()
        handler._send_json({'presence_prob': float('nan')})
        handler.send_response.assert_called_once_with(500)
        self.assertIn('error', json.loads(handler.wfile.getvalue(), parse_constant=self.fail))


if __name__ == "__main__":
    unittest.main()
