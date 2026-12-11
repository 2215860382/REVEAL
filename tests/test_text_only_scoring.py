"""No-model regression for the optional image-path setup in pair scoring."""
import argparse
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TextOnlyScoringTests(unittest.TestCase):
    def test_missing_image_paths_are_permitted_without_changing_image_paths(self):
        source = ROOT / 'src/generate_rubric/construct/contrastive_trace/score_pairs.py'
        tree = ast.parse(source.read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        assignments = {n.targets[0].id: n.value for n in main.body
                       if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
        for memory, keyframes, expected_m, expected_k in [
            (None, None, None, None),
            ('bank', None, Path('bank'), Path('bank')),
            ('bank', 'frames', Path('bank'), Path('frames')),
        ]:
            ns = {'Path': Path, 'args': argparse.Namespace(memory_dir=memory, keyframe_dir=keyframes)}
            actual = []
            for name in ['memory_dir', 'keyframe_dir']:
                actual.append(eval(compile(ast.Expression(assignments[name]), str(source), 'eval'), ns))
            self.assertEqual(actual, [expected_m, expected_k])


if __name__ == '__main__':
    unittest.main()
