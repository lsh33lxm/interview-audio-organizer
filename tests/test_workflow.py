import hashlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import model_files as files
import transcribe_local as tr


class WorkflowTests(unittest.TestCase):
    def test_real_terms_and_hallucination(self):
        terms = tr.TECH.split("、")
        self.assertFalse(tr.prompt_echo("我们集成了 Claude Code、Codex 和 OpenCode。", terms))
        self.assertTrue(tr.prompt_echo("Agent、Skill、Harness、Codex。", terms))
        self.assertTrue(tr.suspicious([{"text": "对，" * 15}], []))

    def test_word_boundaries_and_export(self):
        words = [[0, 4, "原本需要等很久。"], [4, 8, "现在只读缓存。"]]
        text = "".join(w[2] for w in words)
        rows = tr.split_segment(dict(start=0, end=8, text=text, words=words))
        self.assertEqual(rows, words)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            doc = dict(source="demo.wav", duration=8, method="demo", rows=rows)
            tr.render(doc, root, "demo")
            for ext in ("srt", "txt"):
                data = (root / f"demo_逐字稿.{ext}").read_text("utf8")
                self.assertTrue(all(t in data for _, _, t in rows))
            rows[1][0] = 3
            with self.assertRaises(ValueError):
                tr.render(doc, root, "overlap")

    def test_verified_resume(self):
        data = b"fake test data"
        res = io.BytesIO(data[4:])
        res.status = 206
        res.headers = {"Content-Range": "bytes 4-13/14"}
        with tempfile.TemporaryDirectory() as d, patch.dict(files.SHA256, {"test": hashlib.sha256(data).hexdigest()}):
            target = Path(d) / "test"
            (Path(d) / "test.part").write_bytes(data[:4])
            with patch.object(files, "urlopen", return_value=res) as request:
                files.download("https://example.invalid", target)
                self.assertEqual(request.call_args.args[0].headers["Range"], "bytes=4-")
            self.assertEqual(target.read_bytes(), data)
            target.write_bytes(b"corrupt")
            self.assertFalse(files.valid(target))


if __name__ == "__main__":
    unittest.main()
