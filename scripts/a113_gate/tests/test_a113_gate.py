from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import unittest

from scripts import a113_gate as GATE


WIDTH = 80
HEIGHT = 60


def reference_pixels() -> bytearray:
    pixels = bytearray((10, 10, 10) * (WIDTH * HEIGHT))
    # A synthetic anti-aliased glyph field: enough bright and dark coverage to
    # make an all-black/all-white pair ineligible as passing evidence.
    for y in range(10, 20):
        for x in range(20, 60):
            value = 160 + (x % 16)
            offset = (y * WIDTH + x) * 3
            pixels[offset : offset + 3] = bytes((value, value, value))
    return pixels


def write_ppm(path: Path, pixels: bytes, *, width: int = WIDTH, height: int = HEIGHT) -> None:
    path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + pixels)


def args_for(scroll: Path, reference: Path) -> argparse.Namespace:
    return argparse.Namespace(
        scroll=str(scroll),
        reference=str(reference),
        left=0,
        top=0,
        right=0,
        bottom=0,
        channel_tolerance=12,
        max_bad_ratio=0.0005,
        max_worst_row_ratio=0.01,
    )


class EvaluationTests(unittest.TestCase):
    def test_small_codec_noise_passes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = reference_pixels()
            scroll = bytearray(reference)
            for offset in range(0, len(scroll), 97):
                scroll[offset] = min(255, scroll[offset] + 3)
            write_ppm(root / "scroll.ppm", scroll)
            write_ppm(root / "reference.ppm", reference)

            status, reasons, metrics = GATE.evaluate(
                args_for(root / "scroll.ppm", root / "reference.ppm")
            )

            self.assertEqual("PASS", status)
            self.assertEqual([], reasons)
            self.assertEqual(0, metrics["comparison"]["bad_pixels"])
            self.assertEqual(3, metrics["comparison"]["max_channel_delta"])

    def test_one_stale_row_fails_both_damage_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reference = reference_pixels()
            scroll = bytearray(reference)
            row_start = 30 * WIDTH * 3
            scroll[row_start : row_start + WIDTH * 3] = bytes((240, 20, 20)) * WIDTH
            write_ppm(root / "scroll.ppm", scroll)
            write_ppm(root / "reference.ppm", reference)

            status, reasons, metrics = GATE.evaluate(
                args_for(root / "scroll.ppm", root / "reference.ppm")
            )

            self.assertEqual("FAIL", status)
            self.assertEqual(80, metrics["comparison"]["bad_pixels"])
            self.assertEqual(1.0, metrics["comparison"]["worst_row_bad_ratio"])
            self.assertTrue(any("mismatch ratio" in reason for reason in reasons))
            self.assertTrue(any("worst damaged row" in reason for reason in reasons))

    def test_blank_reference_cannot_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            blank = bytes((10, 10, 10)) * (WIDTH * HEIGHT)
            write_ppm(root / "scroll.ppm", blank)
            write_ppm(root / "reference.ppm", blank)

            status, reasons, _ = GATE.evaluate(
                args_for(root / "scroll.ppm", root / "reference.ppm")
            )

            self.assertEqual("FAIL", status)
            self.assertTrue(any("bright glyph" in reason for reason in reasons))
            self.assertTrue(any("uniform" in reason for reason in reasons))

    def test_malformed_and_mismatched_captures_are_infrastructure_errors(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            malformed = root / "malformed.ppm"
            malformed.write_bytes(b"not a ppm")
            reference = root / "reference.ppm"
            write_ppm(reference, reference_pixels())
            with self.assertRaises(GATE.InfraError):
                GATE.evaluate(args_for(malformed, reference))

            smaller = root / "smaller.ppm"
            write_ppm(smaller, bytes((10, 10, 10)) * 4, width=2, height=2)
            with self.assertRaisesRegex(GATE.InfraError, "dimensions disagree"):
                GATE.evaluate(args_for(smaller, reference))

    def test_binary_raster_may_start_with_whitespace_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "leading-whitespace.ppm"
            pixels = bytes((10, 13, 32, 9, 0, 255))
            write_ppm(path, pixels, width=2, height=1)

            width, height, decoded = GATE._read_ppm(path)

            self.assertEqual((2, 1), (width, height))
            self.assertEqual(pixels, decoded)


if __name__ == "__main__":
    unittest.main()
