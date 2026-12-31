import contextlib
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import Mock, MagicMock, patch
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image

import ultra_gui as gui
import vectorize_ultra as v


class Regressions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.out = self.folder / "out.svg"
        self.fg = np.zeros((64, 64), bool)
        self.fg[8:-8, 8:-8] = True
        self.rgb = np.zeros((64, 64, 3), np.float32)
        self.rgb[self.fg] = 80
        self.canvas = np.where(self.fg[..., None], self.rgb, 255)
        self.sal = np.ones(self.fg.shape, np.float32)

    def test_header_limit_before_decode(self):
        image = MagicMock()
        image.__enter__.return_value = image
        image.size = (16000, 8001)
        with patch.object(Image, "open", return_value=image):
            with self.assertRaisesRegex(ValueError, "16000 x 8001.*128000000"):
                v.load_rgba("large.png")
        for method in (image.load, image.getexif, image.draft, image.resize, image.convert):
            method.assert_not_called()
        with patch.object(Image, "open", side_effect=Image.DecompressionBombError("too large")):
            with self.assertRaisesRegex(ValueError, "safe decoding limit"):
                v.load_rgba("bomb.jpg")

    def test_draft_before_decode_and_orientation(self):
        src = self.folder / "rotated.jpg"
        img = Image.new("RGB", (80, 40), "red")
        img.paste("blue", (0, 0, 40, 40))
        exif = Image.Exif()
        exif[0x0112] = 6
        img.save(src, exif=exif)
        with Image.open(src) as image:
            def draft(mode, size):
                self.assertTrue(image.tile)
                return original(mode, size)
            original = image.draft
            with patch.object(Image, "open", return_value=image), patch.object(image, "draft", side_effect=draft) as spy:
                result = v.load_rgba(src, 200)
            spy.assert_called_once_with("RGB", (20, 10))
        self.assertEqual(result.shape, (20, 10, 4))
        self.assertGreater(result[0, 0, 2], 220)
        self.assertGreater(result[-1, 0, 0], 220)

    def test_invalid_limits(self):
        for limit in (0, -10, 1.5):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                v.load_rgba("missing", limit)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                v.vectorize_ultra("missing", self.out, max_pixels=limit)
            self.assert_cli_error(["missing", "--max-pixels", str(limit)], "positive integer")

    def assert_cli_error(self, args, message):
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit) as ex:
            v.parse_cli_args(args)
        self.assertEqual(ex.exception.code, 2)
        self.assertIn(message, err.getvalue())

    def test_reject_source_aliases(self):
        src = self.folder / "source.png"
        src.write_bytes(b"original")
        aliases = [src, os.path.relpath(src), self.out]
        os.link(src, self.out)
        if os.name == "nt":
            aliases.append(src.with_name("SOURCE.PNG"))
        for alias in aliases:
            self.assert_cli_error([str(src.resolve()), str(alias)], "different files")
            with self.assertRaisesRegex(ValueError, "different files"):
                v.vectorize_ultra(src.resolve(), alias)
        self.assertEqual(src.read_bytes(), b"original")
        self.assert_cli_error(["missing.png", "./missing.png"], "different files")

    def test_atomic_replace(self):
        self.out.write_bytes(b"original")

        def fail(tmp, dest):
            self.assertEqual(Path(tmp).parent, self.out.resolve().parent)
            self.assertTrue(tmp.endswith(".svg.tmp"))
            self.assertEqual(ET.parse(tmp).getroot().get("width"), "10")
            self.assertEqual(dest, self.out)
            raise OSError("replace failed")

        with patch.object(os, "replace", side_effect=fail), self.assertRaisesRegex(OSError, "replace failed"):
            v.write_svg(self.out, 10, 20, [], "")
        self.assertEqual(self.out.read_bytes(), b"original")
        self.assertEqual(list(self.folder.iterdir()), [self.out])
        v.write_svg(self.out, 10, 20, [], "")
        self.assertEqual(ET.parse(self.out).getroot().get("height"), "20")
        self.assertEqual(list(self.folder.iterdir()), [self.out])

    def test_diagonal_outer_loops(self):
        squares = [
            [(0, -1), (0, 0), (1, 0), (1, -1), (0, -1)],
            [(0, 1), (0, 0), (-1, 0), (-1, 1), (0, 1)],
        ]
        chains = []
        for region, square in enumerate(squares, 1):
            for a, b in zip(square, square[1:]):
                angle = np.arctan2(b[1] - a[1], b[0] - a[0])
                chains.append((a, b, np.array([a, b]), angle, angle, False, region))
        with patch.object(v, "fit_chain_segments", return_value=([], None)) as fit:
            v.fit_continuous_outer_loops(chains, 0.1)
        self.assertEqual(fit.call_count, 2)
        for call, square in zip(fit.call_args_list, squares):
            np.testing.assert_array_equal(call.args[0], square)

    def test_timeout_discards_open_page(self):
        stale, fresh = Mock(), Mock()
        stale.is_closed.return_value = False
        provider = gui.PlaywrightPageProvider()
        self.addCleanup(provider.close)
        with patch.object(v, "playwright_session", side_effect=[contextlib.closing(stale), contextlib.closing(fresh)]), patch.object(
            v, "render_feedback", side_effect=TimeoutError("stalled")
        ):
            self.assertEqual(v.refine_svg(self.rgb, self.fg, self.sal, [], [], "", page_provider=provider), 0)
            stale.close.assert_called_once()
            self.assertIs(provider.get_page(), fresh)

    def test_transparent_square(self):
        defs = []
        self.assertEqual(v.soften_transitions(self.rgb, self.canvas, self.fg, 30000, defs), [])
        self.assertFalse(defs)

    def test_residual_background(self):
        def details(bg):
            canvas = np.where(self.fg[..., None], self.rgb, bg)
            canvas[8:24, 8:24] += 75
            paths = v.synthesize_residual_details(self.rgb, canvas, self.fg, self.sal, 7, 30000)
            self.assertTrue((canvas[~self.fg] == bg).all())
            return paths
        self.assertTrue(details(0))
        self.assertEqual(details(0), details(255))

    def test_defs_budget(self):
        def budget(size):
            def soften(*args):
                args[-1].append("x" * size)
                return ["circle"]
            with patch.object(v, "render_feedback", return_value=self.canvas), patch.object(
                v, "soften_transitions", side_effect=soften
            ), patch.object(v, "synthesize_residual_details", return_value=[]) as residual:
                v.refine_svg(self.rgb, self.fg, self.sal, [], [], "", page=Mock())
                return residual.call_args.args[-1]
        self.assertEqual(budget(0) - budget(1000), 1000)

    def test_small_render(self):
        page = Mock()
        page.screenshot.return_value = cv2.imencode(".png", np.zeros((5, 8, 3), np.uint8))[1].tobytes()
        self.assertEqual(v.render_feedback(page, "<svg/>").shape, (5, 8, 3))
        self.assertIn("svg{display:block}", page.set_content.call_args.args[0])

    def test_dark_regions(self):
        for transparent in (False, True):
            with self.subTest(transparent=transparent):
                rgba = np.full((160, 192, 4), 255, np.uint8)
                rgba[:, :96, :3] = (10, 20, 80)
                rgba[:, 96:, :3] = (90, 10, 10)
                if transparent:
                    rgba = np.pad(rgba, ((10, 10), (10, 10), (0, 0)))
                v.vectorize_cel_mode(rgba, self.out, transparent)
                svg = self.out.read_text()
                self.assertIn("#0a1450", svg)
                self.assertIn("#5a0a0a", svg)
                self.assertEqual('clipPath id="sil"' in svg, transparent)
                ET.fromstring(svg)

    def test_session_exception(self):
        api = MagicMock()
        browser = api.sync_playwright.return_value.__enter__.return_value.chromium.launch.return_value
        error = ValueError("caller")
        with patch.dict(sys.modules, {"playwright.sync_api": api}), self.assertRaises(ValueError) as raised:
            with v.playwright_session() as page:
                self.assertIs(page, browser.new_page.return_value)
                raise error
        self.assertIs(raised.exception, error)
        page.close.assert_called_once()
        browser.close.assert_called_once()

    def test_session_startup_failure(self):
        api = MagicMock()
        browser = api.sync_playwright.return_value.__enter__.return_value.chromium.launch.return_value
        browser.new_page.side_effect = OSError("failed")
        with patch.dict(sys.modules, {"playwright.sync_api": api}), v.playwright_session() as page:
            self.assertIsNone(page)
            browser.close.assert_called_once()
            api.sync_playwright.return_value.__exit__.assert_called_once()

    def test_close_discards_partial_output(self):
        provider = gui.PlaywrightPageProvider()
        with patch.object(v, "vectorize_ultra", side_effect=lambda *a, **kw: provider.cancel.set()):
            with self.assertRaises(InterruptedError):
                gui.convert(self.folder / "a.png", None, "photo", page_provider=provider)
        self.assertFalse(list(self.folder.iterdir()))
        self.assertIsNone(provider.get_page())

    def test_photo(self):
        rgba = np.dstack((self.rgb, self.fg * 255)).astype(np.uint8)
        page = Mock()
        page.screenshot.return_value = cv2.imencode(".png", self.canvas.astype(np.uint8))[1].tobytes()
        for active in (page, None):
            with patch.object(v, "playwright_session", return_value=contextlib.nullcontext(active)):
                v.vectorize_photo_mode(rgba, self.out, True, n_slic=64, target_regions=8)
                self.assertTrue(ET.parse(self.out).findall(".//{*}path"))
                self.out.unlink()
        self.assertEqual(page.screenshot.call_count, 4)

    def test_cli(self):
        for cmd, mode in [("--mode cel input.png out.svg", "cel"), ("input.png --mode=photo out.svg", "photo")]:
            args = v.parse_cli_args(cmd.split())
            self.assertEqual((args.input, args.output, args.mode), ("input.png", "out.svg", mode))
        self.assertEqual(v.parse_cli_args(["a", "--max-pixels", "99"]).max_pixels, 99)
        for cmd, code in [("--help", 0), ("a --mode bad", 2), ("a --oops", 2)]:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ex:
                v.parse_cli_args(cmd.split())
            self.assertEqual(ex.exception.code, code)
        with self.assertRaises(ValueError):
            v.vectorize_ultra("missing", self.out, force_mode="bad")

    def test_convert(self):
        src = self.folder / "a.png"
        with patch.object(v, "vectorize_ultra") as convert:
            first = gui.convert(src, None, None)
            second = gui.convert(src, None, None)
            self.assertEqual(second.name, "a_ultra (2).svg")
            convert.side_effect = ValueError
            with self.assertRaises(ValueError):
                gui.convert(src, None, None)
            self.assertEqual(set(self.folder.iterdir()), {first, second})

    def test_summary(self):
        self.assertIn("已取消 2 張", gui.batch_summary(["已取消", "完成  a", "已取消"]))

    def test_lazy_provider(self):
        pages = [Mock() for _ in range(3)]
        for page in pages:
            page.is_closed.return_value = False
        with patch.object(v, "playwright_session", side_effect=list(map(contextlib.nullcontext, pages))) as start:
            provider = gui.PlaywrightPageProvider()
            src = self.folder / "a.png"
            Image.new("RGB", (64, 64), "red").save(src)
            with patch.object(v, "vectorize_cel_mode"), patch.object(
                v, "detect_image_domain", return_value=("cel", {"has_transparency": False})
            ):
                for mode in (None, "cel"):
                    v.vectorize_ultra(src, self.out, mode, page_provider=provider)
            start.assert_not_called()
            self.assertIs(provider.get_page(), provider.get_page())
            pages[0].is_closed.return_value = True
            self.assertIs(provider.get_page(), pages[1])
            pages[1].on.call_args.args[1](pages[1])
            self.assertIs(provider.get_page(), pages[2])
            provider.close()

    def test_portable_import(self):
        with patch.object(sys, "platform", "linux"):
            module = runpy.run_path(gui.__file__)
            module["enable_drop"](None, None)()
            self.assertNotIn("SUBCLASSPROC", module)
