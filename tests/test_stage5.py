"""Verification tests for Stage 5 (notebook fixes, requirements, and .gitignore)."""

from __future__ import annotations

import json
import unittest

from src import config


class TestStage5Deliverables(unittest.TestCase):
    """Verify notebook bug fixes, updated requirements, and gitignore rules."""

    def test_notebook_is_valid_json_and_fixes_bugs(self) -> None:
        nb_path = config.PROJECT_ROOT / "Satellite_Image_Classification_With_Tensorflow.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))

        cells = nb["cells"]
        self.assertEqual(cells[0]["cell_type"], "markdown")
        intro_text = "".join(cells[0]["source"])
        self.assertIn("eurosat/rgb", intro_text)
        self.assertIn("3 RGB channels", intro_text)

        all_code = "\n".join(
            "".join(c.get("source", [])) for c in cells if c.get("cell_type") == "code"
        )
        # Missing results dir fix
        self.assertIn('os.makedirs("results", exist_ok=True)', all_code)
        # Row-normalization fix (no axis=0 bug)
        self.assertIn("cmn.sum(axis=1)[:, np.newaxis]", all_code)
        self.assertNotIn("cmn.sum(axis=0)[:, np.newaxis]", all_code)

        # Ensure plt.savefig is outside loops in show_batch & show_predicted_samples
        for c in cells:
            if c.get("cell_type") != "code":
                continue
            src = "".join(c.get("source", []))
            if "def show_batch(batch):" in src:
                self.assertIn('\n  plt.savefig("sample-images.png")', src)
                self.assertNotIn('      plt.savefig("sample-images.png")', src)
            if "def show_predicted_samples():" in src:
                self.assertIn('\n  plt.savefig("predicted-sample-images.png")', src)
                self.assertNotIn('      plt.savefig("predicted-sample-images.png")', src)

    def test_requirements_and_gitignore_configured(self) -> None:
        req_text = (config.PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("streamlit>=1.40.0", req_text)
        self.assertIn("tf-keras", req_text)

        gi_text = (config.PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        for pattern in (".venv/", "__pycache__/", "*.h5", "*.zip"):
            self.assertIn(pattern, gi_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)

