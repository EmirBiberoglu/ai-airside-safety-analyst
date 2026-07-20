from pathlib import Path
import py_compile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class ReleaseSmokeTest(unittest.TestCase):
    def test_required_files_exist(self):
        required = [
            ROOT / 'app.py',
            ROOT / 'requirements.txt',
            ROOT / 'README.md',
            ROOT / 'LICENSE',
            ROOT / 'models' / 'fod_yolo11n_fod_a_v1.pt',
            ROOT / 'models' / 'patchcore_airside_prototype.ckpt',
        ]
        for path in required:
            self.assertTrue(path.is_file(), f'Missing required file: {path}')

    def test_python_syntax(self):
        scripts = list(ROOT.glob('*.py'))
        self.assertGreater(len(scripts), 0)
        for script in scripts:
            py_compile.compile(str(script), doraise=True)

if __name__ == '__main__':
    unittest.main()
