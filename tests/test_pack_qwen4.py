import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import pack_qwen4 as pack


class EngramLayoutTest(unittest.TestCase):
    def test_compact_and_legacy_offsets_address_identical_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack.create_fixture(root)
            checkpoint = pack.Checkpoint(root, root / pack.INDEX)
            self.addCleanup(checkpoint.close)
            compact, legacy = io.BytesIO(), io.BytesIO()
            pack.pack_engram(compact, checkpoint)
            pack.pack_engram(legacy, checkpoint, legacy_pages=True)

        data, pages = compact.getvalue(), legacy.getvalue()
        small = pack.ENGRAM.unpack_from(data)
        large = pack.ENGRAM.unpack_from(pages)
        self.assertEqual((small[3], small[12]), (72, 1))
        self.assertEqual((large[3], large[12]), (4096, 0))
        self.assertEqual(small[13], len(data))
        self.assertEqual(large[13], len(pages))
        self.assertEqual(small[14:30], large[14:30])
        self.assertEqual(small[46:], large[46:])
        small_offset, large_offset = 512, 4096
        for count, start, page_start in zip(small[14:30], small[30:46], large[30:46]):
            self.assertEqual((start, page_start), (small_offset, large_offset))
            for _ in range(count):
                self.assertEqual(data[small_offset:small_offset + 72],
                                 pages[large_offset:large_offset + 72])
                small_offset += 72
                large_offset += 4096
        self.assertEqual((small_offset, large_offset), (len(data), len(pages)))
