"""Static checks for portable builder inputs; no data, model, or API calls."""
import argparse
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class PreparationInterfacesTests(unittest.TestCase):
    def test_siglip_api_is_valid_without_local_checkpoint(self):
        source = ROOT / 'src/build_memory/build_single_similarity.py'
        tree = ast.parse(source.read_text())
        guarded = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                       and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                               and c.func.attr == 'error' and c.args
                               and isinstance(c.args[0], ast.Constant)
                               and c.args[0].value == '--siglip-model or --siglip-api-url is required unless --no-visual'
                               for c in [x.value for x in n.body if isinstance(x, ast.Expr)]))
        expr = compile(ast.Expression(guarded.test), str(source), 'eval')
        for model, url, errors in [(None, None, True), ('checkpoint', None, False),
                                   (None, 'http://localhost:9000', False)]:
            self.assertEqual(eval(expr, {'args': argparse.Namespace(siglip_model=model, siglip_api_url=url)}), errors)

    def test_example_stream_configs_are_explicit(self):
        import yaml
        ego = yaml.safe_load((ROOT / 'configs/examples/egolife.yaml').read_text())
        egor = yaml.safe_load((ROOT / 'configs/examples/egor1.yaml').read_text())
        self.assertEqual(ego['benchmark']['name'], 'egolife')
        self.assertTrue(ego['benchmark']['egolife_root'])
        self.assertEqual(egor['memory']['cache_dir'], ego['memory']['cache_dir'])
        lvb = yaml.safe_load((ROOT / 'configs/examples/longvideobench.yaml').read_text())
        self.assertIsNone(lvb['benchmark']['duration_groups'])


if __name__ == '__main__':
    unittest.main()
