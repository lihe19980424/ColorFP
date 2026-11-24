"""Exercise range assembly/resume without network or model downloads."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .download_models import download_file


class RangeDownloadTests(unittest.TestCase):
    def test_resume_assembles_exact_bytes_and_checks_digest(self):
        size = 129 * 1024 * 1024 + 7
        block = bytes(range(256)) * 4096
        expected = hashlib.sha256()
        for start in range(0, size, len(block)):
            expected.update(block[:min(len(block), size - start)])

        def fetch(repo, revision, name, start, end, total, folder):
            self.assertEqual(total, size)
            path = folder / f"range_{start}_{end}"
            with path.open("wb") as output:
                for offset in range(start, end + 1, len(block)):
                    n = min(len(block), end + 1 - offset)
                    shifted = offset % 256
                    output.write((block + block[:256])[shifted:shifted + n])
            return path

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weights.bin.part").write_bytes(block[:12345])
            item = {"rfilename": "weights.bin", "size": size,
                    "lfs": {"sha256": expected.hexdigest()}}
            with patch("colorfp_experiments.download_models.download_range", side_effect=fetch):
                result = download_file(root, "repo", "revision", item, range_workers=3)
            self.assertEqual(result["sha256"], expected.hexdigest())
            self.assertEqual((root / "weights.bin").stat().st_size, size)
            self.assertFalse((root / "weights.bin.part").exists())
            self.assertEqual(download_file(root, "repo", "revision", item), result)
            item["lfs"]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                download_file(root, "repo", "revision", item)


if __name__ == "__main__":
    unittest.main()
