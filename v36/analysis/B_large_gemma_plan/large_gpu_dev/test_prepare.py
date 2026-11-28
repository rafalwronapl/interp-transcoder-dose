import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from prepare import spec, verify_host


class HardwareTests(unittest.TestCase):
    def check(self, size, capacity, disk):
        cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True,
                               mem_get_info=lambda device: (capacity, capacity))
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {"torch": SimpleNamespace(cuda=cuda)}), patch("prepare.shutil.disk_usage", return_value=SimpleNamespace(free=disk)):
            verify_host(size, Path(tmp))

    def test_supported(self):
        for size, gpu, disk, layer in [("12", 48, 40, 24), ("27", 80, 80, 31)]:
            self.check(size, gpu * 10**9, disk * 10**9)
            self.assertEqual(spec(size)[1]["layer"], layer)

    def test_insufficient_hardware(self):
        for size, gpu, disk in [("12", 24, 100), ("27", 48, 100), ("12", 48, 25)]:
            with self.assertRaises(RuntimeError):
                self.check(size, gpu * 10**9, disk * 10**9)


if __name__ == "__main__":
    unittest.main()
