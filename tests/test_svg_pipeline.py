import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import vectorize_ultra as vu


class TestSvgPipeline(unittest.TestCase):
    def test_exif_orientation_transpose_and_max_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "exif_rot.jpg"
            img = Image.new("RGB", (60, 30), (200, 50, 50))
            exif = Image.Exif()
            exif[0x0112] = 6  # Rotate 90 CW -> transposed shape should be (height=60, width=30)
            img.save(p, exif=exif)

            rgba = vu.load_rgba(str(p))
            self.assertEqual(rgba.shape[:2], (60, 30))

            capped = vu.load_rgba(str(p), max_pixels=450)
            self.assertLessEqual(capped.shape[0] * capped.shape[1], 460)
            self.assertGreater(capped.shape[0], capped.shape[1])

    def test_transparent_empty_image_produces_valid_empty_svg(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "empty.png"
            out = Path(tmp) / "empty.svg"
            Image.new("RGBA", (32, 24), (0, 0, 0, 0)).save(src)

            vu.vectorize_ultra(str(src), str(out))
            self.assertTrue(out.is_file())
            root = ET.fromstring(out.read_text(encoding="utf-8"))
            self.assertTrue(root.tag.endswith("svg"))
            self.assertEqual(root.attrib.get("width"), "32")
            self.assertEqual(root.attrib.get("height"), "24")

    def test_closed_loop_circular_smoothing_has_no_seam_kink(self):
        m = 64
        theta = np.linspace(0.0, 2.0 * np.pi, m, endpoint=False)
        pts = np.stack([50.0 + 20.0 * np.cos(theta), 50.0 + 20.0 * np.sin(theta)], axis=1)
        # Add symmetric small bump across index 0/m-1
        pts[0, 0] += 0.5
        pts = np.vstack([pts, pts[0:1]])

        blurred = vu._circular_gaussian_blur(pts, sigma=3.0, closed=True)
        self.assertTrue(np.allclose(blurred[0], blurred[-1]))
        # Tangents across vertex 0 must remain smooth and continuous
        v_in = blurred[0] - blurred[-2]
        v_out = blurred[1] - blurred[0]
        cos_seam = float(np.dot(v_in, v_out) / (np.linalg.norm(v_in) * np.linalg.norm(v_out)))
        self.assertGreater(cos_seam, 0.99)

    def test_radial_gradient_ridge_bias_stays_near_mean_not_black(self):
        # Construct an orange/red mask with very few pixels near r_max so outer stop has weak support
        h, w = 80, 80
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.hypot(xx - 40.0, yy - 40.0)
        mask = (r <= 30.0).astype(np.uint8)
        orig_rgb = np.zeros((h, w, 3), dtype=np.float32)
        orig_rgb[..., 0] = 240.0
        orig_rgb[..., 1] = np.clip(200.0 - 3.0 * r, 80.0, 220.0)
        orig_rgb[..., 2] = 70.0

        # Directly verify _solve_gradient_stops when the outer bin has 0 samples
        u_s = np.linspace(0.0, 0.55, 200)
        cols_s = np.tile(np.array([240.0, 140.0, 70.0]), (len(u_s), 1))
        mean_rgb = cols_s.mean(axis=0)
        _, stop_cols, _, _ = vu._solve_gradient_stops(u_s, cols_s, n_stops=4, mean_rgb=mean_rgb)
        # Weakly supported outer stop (index -1) must stay near mean_rgb, NOT collapse toward black (0,0,0)
        self.assertGreater(stop_cols[-1, 0], 200.0)
        self.assertLess(np.linalg.norm(stop_cols[-1] - mean_rgb), 5.0)

        defs = []
        fill_str, _, _ = vu.fit_region_fill(mask, orig_rgb, 0, 0, 1.0, defs)
        self.assertTrue(fill_str.startswith("url(#") or fill_str.startswith("#"))

    def test_soften_transitions_places_gradients_in_defs(self):
        h, w = 80, 80
        fg = np.ones((h, w), dtype=bool)
        orig = np.full((h, w, 3), 200.0, dtype=np.float32)
        canvas = np.full((h, w, 3), 100.0, dtype=np.float32)
        # Create a sharp artificial step in canvas to trigger transition softening
        canvas[:, 40:] = 200.0
        defs = []
        shapes = vu.soften_transitions(orig, canvas, fg, budget=10000, defs=defs)
        self.assertGreater(len(shapes), 0)
        self.assertEqual(len(defs), len(shapes))
        for d in defs:
            self.assertIn("<radialGradient", d)
        for s in shapes:
            self.assertNotIn("<radialGradient", s)
            self.assertTrue(s.startswith("<circle "))

    def test_detect_corners_accuracy(self):
        # Closed square: 16 pts per side -> 4 corners
        side = np.linspace(0, 40, 17)[:-1]
        sq = np.vstack([
            np.column_stack([side, np.zeros_like(side)]),
            np.column_stack([np.full_like(side, 40), side]),
            np.column_stack([40 - side, np.full_like(side, 40)]),
            np.column_stack([np.zeros_like(side), 40 - side]),
        ])
        sq_closed = np.vstack([sq, sq[0:1]])
        corners = vu.detect_corners(sq_closed, closed=True, win=5, angle_deg=45.0)
        self.assertEqual(corners, [0, 16, 32, 48])

        # Smooth closed circle: 0 corners
        th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        circ = np.column_stack([30 * np.cos(th), 30 * np.sin(th)])
        circ = np.vstack([circ, circ[0:1]])
        self.assertEqual(vu.detect_corners(circ, closed=True, win=5, angle_deg=45.0), [])

        # Open L-shape: 1 corner at index 20
        leg1 = np.column_stack([np.linspace(0, 40, 21), np.zeros(21)])
        leg2 = np.column_stack([np.full(20, 40.0), np.linspace(2, 40, 20)])
        l_pts = np.vstack([leg1, leg2])
        self.assertEqual(vu.detect_corners(l_pts, closed=False, win=5, angle_deg=45.0), [20])

    def test_end_to_end_synthetic_cel_svg(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "cel_sample.png"
            out = Path(tmp) / "cel_sample.svg"
            im = Image.new("RGBA", (64, 64), (245, 245, 245, 255))
            draw = ImageDraw.Draw(im)
            draw.ellipse((12, 12, 52, 52), fill=(230, 80, 90, 255), outline=(20, 20, 25, 255), width=3)
            im.save(src)

            vu.vectorize_ultra(str(src), str(out), force_mode="cel")
            self.assertTrue(out.is_file())
            xml_text = out.read_text(encoding="utf-8")
            root = ET.fromstring(xml_text)
            self.assertTrue(root.tag.endswith("svg"))
            paths = root.findall(".//{http://www.w3.org/2000/svg}path")
            self.assertGreater(len(paths), 0)


if __name__ == "__main__":
    unittest.main()
