"""Synthetic dataset manifests and environment snapshots; no videos/models needed."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DatasetInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.videos = self.root / 'videos'
        self.videos.mkdir()
        # Existence-only fixture, not a video. No decoding is claimed.
        (self.videos / 'present.mp4').touch()
        self.rows = [{'key': 'present', 'qa': [{'question': 'Q?\n(A) x\n(B) y',
                                              'answer': 'B', 'question_type': ['temporal']}]},
                     {'key': 'missing', 'qa': [{'question': 'Q2?\n(A) x\n(B) y', 'answer': 'A'}]}]
        self.meta = self.root / 'meta.jsonl'
        self.meta.write_text('\n'.join(json.dumps(row) for row in self.rows))
        self.cfg = {'benchmark': {'name': 'lvbench', 'meta_path': str(self.meta),
                                  'video_dir': str(self.videos)}}
        self.tool = load_tool('inspect_dataset')

    def test_loaded_manifest_has_no_raw_question_answer_or_paths(self):
        report = self.tool.inspect(self.cfg)
        self.assertEqual(report['loaded_questions'], 1)
        self.assertEqual(report['loaded_unique_videos_or_people'], 1)
        self.assertEqual(report['records'][0]['sample_idx'], 0)
        self.assertEqual(report['records'][0]['question_type'], 'temporal')
        text = json.dumps(report)
        self.assertNotIn(str(self.root), text)
        self.assertNotIn('Q?', text)
        self.assertNotIn('"answer"', text)

    def test_availability_change_changes_manifest(self):
        first = self.tool.inspect(self.cfg)
        (self.videos / 'missing.mp4').touch()
        second = self.tool.inspect(self.cfg)
        self.assertEqual(second['loaded_questions'], 2)
        self.assertNotEqual(first['loaded_questions_manifest_sha256'],
                            second['loaded_questions_manifest_sha256'])

    def test_question_or_gold_changes_identity(self):
        first = self.tool.inspect(self.cfg)
        self.rows[0]['qa'][0]['answer'] = 'A'
        self.meta.write_text('\n'.join(json.dumps(row) for row in self.rows))
        second = self.tool.inspect(self.cfg)
        self.assertNotEqual(first['loaded_questions_manifest_sha256'],
                            second['loaded_questions_manifest_sha256'])

    def test_empty_input_fails(self):
        (self.videos / 'present.mp4').unlink()
        with self.assertRaisesRegex(ValueError, 'No samples loaded'):
            self.tool.inspect(self.cfg)

    def test_expected_count_fails_before_output(self):
        import yaml
        config = self.root / 'dataset.yaml'
        config.write_text(yaml.safe_dump(self.cfg))
        out = self.root / 'manifest.json'
        proc = subprocess.run([sys.executable, str(ROOT / 'tools/inspect_dataset.py'),
                               '--config', str(config), '--out', str(out),
                               '--expect-questions', '1267'], capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(out.exists())
        self.assertIn('count does not match', proc.stderr)

    def test_evaluation_loader_arguments_stay_aligned(self):
        import ast
        runner = ast.parse((ROOT / 'experiments/reveal_27b.py').read_text())
        fun = next(n for n in runner.body if isinstance(n, ast.FunctionDef) and n.name == 'load_samples')
        # This test guards benchmark coverage, not semantic equivalence of all future changes.
        text = ast.unparse(fun)
        for name in ['videomme', 'lvbench', 'longvideobench', 'egolife', 'egor1_manual',
                     'egor1_gemini', 'egor1_both']:
            self.assertIn(name, text)
            self.assertIn(name, (ROOT / 'tools/inspect_dataset.py').read_text())


class EnvironmentCaptureTests(unittest.TestCase):
    def test_current_host_report_is_labelled_and_does_not_read_secrets(self):
        tool = load_tool('capture_environment')
        with mock.patch.object(tool, 'hardware', return_value={'note': 'fake'}), \
             mock.patch.object(tool, 'command', return_value=None):
            report = tool.collect('preparation')
        self.assertFalse(report['historical_environment_claimed'])
        self.assertFalse(report['model_weights_loaded'])
        self.assertEqual(report['purpose'], 'preparation')
        self.assertNotIn('environ', report)
        self.assertNotIn('hostname', report)
        self.assertIn('torch', report['package_versions'])

    def test_help_only(self):
        for name in ['inspect_dataset', 'capture_environment']:
            proc = subprocess.run([sys.executable, str(ROOT / 'tools' / (name + '.py')), '--help'],
                                  capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == '__main__':
    unittest.main()
