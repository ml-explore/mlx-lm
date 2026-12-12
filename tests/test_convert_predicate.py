# Copyright © 2026 Apple Inc.

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mlx_lm import convert


class TestQuantPredicateFiles(unittest.TestCase):
    def test_json_exact_glob_and_config_unwrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            recipe_path = Path(tmp) / "moe_recipe.json"
            recipe_path.write_text(
                json.dumps(
                    {
                        "bits": 4,
                        "group_size": 64,
                        "mode": "affine",
                        "*.mlp.gate": False,
                        "*switch_mlp*": {"bits": 3, "group_size": 64},
                        "model.layers.0.self_attn.o_proj": {"bits": 8},
                    }
                ),
                encoding="utf-8",
            )
            pred = convert.file_quant_predicate_builder(recipe_path)
            self.assertIs(pred("model.layers.2.mlp.gate", None), False)
            self.assertEqual(
                pred("model.layers.2.mlp.switch_mlp.down_proj", None),
                {"group_size": 64, "bits": 3, "mode": "affine"},
            )
            self.assertEqual(
                pred("model.layers.0.self_attn.o_proj", None),
                {"group_size": 64, "bits": 8, "mode": "affine"},
            )
            self.assertEqual(
                pred("model.layers.5.self_attn.q_proj", None),
                {"group_size": 64, "bits": 4, "mode": "affine"},
            )

            # Unwrap config.json["quantization"] directly
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_moe",
                        "quantization": {
                            "group_size": 64,
                            "bits": 4,
                            "mode": "affine",
                            "lm_head": {"group_size": 64, "bits": 6, "mode": "affine"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            cfg_pred = convert.file_quant_predicate_builder(cfg_path)
            self.assertEqual(
                cfg_pred("lm_head", None),
                {"group_size": 64, "bits": 6, "mode": "affine"},
            )
            self.assertEqual(
                cfg_pred("model.layers.1.self_attn.k_proj", None),
                {"group_size": 64, "bits": 4, "mode": "affine"},
            )

    def test_toml_ordered_rules_and_cli_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            toml_path = Path(tmp) / "predicate.toml"
            toml_path.write_text(
                "bits = 4\ngroup_size = 64\n\n"
                '[[rules]]\npattern = "*.mlp.gate"\nquantize = false\n\n'
                '[[rules]]\npattern = "*experts*"\nbits = 4\n\n'
                '[[rules]]\npattern = "model.layers.0.*"\nbits = 8\n',
                encoding="utf-8",
            )
            pred = convert.file_quant_predicate_builder(toml_path)
            # First matching rule wins: layer 0 gate stays False and layer 0 experts stay 4-bit.
            self.assertIs(pred("model.layers.0.mlp.gate", None), False)
            self.assertEqual(
                pred("model.layers.0.mlp.experts.down_proj", None)["bits"], 4
            )
            self.assertEqual(pred("model.layers.0.self_attn.o_proj", None)["bits"], 8)
            self.assertEqual(pred("model.layers.3.self_attn.q_proj", None)["bits"], 4)

            # Case-insensitive glob match (e.g. "*a_log*" matching "linear_attn.A_log")
            case_path = Path(tmp) / "case.json"
            case_path.write_text(
                json.dumps(
                    {
                        "bits": 4,
                        "group_size": 64,
                        "rules": [{"pattern": "*a_log*", "quantize": False}],
                    }
                ),
                encoding="utf-8",
            )
            case_pred = convert.file_quant_predicate_builder(case_path)
            self.assertIs(case_pred("model.layers.0.linear_attn.A_log", None), False)

            parser = convert.configure_parser()
            args = parser.parse_args(
                ["--hf-path", "org/model", "-q", "--quant-predicate", str(toml_path)]
            )
            self.assertEqual(args.quant_predicate, str(toml_path))

    def test_convert_rejects_unknown_recipe_or_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch(
                "mlx_lm.convert.load", return_value=(mock.MagicMock(), None, {})
            ):
                with self.assertRaisesRegex(ValueError, "Invalid quant recipe"):
                    convert.convert(
                        "dummy",
                        mlx_path=str(Path(tmp) / "out"),
                        quantize=True,
                        quant_predicate="nonexistent_recipe.json",
                    )


if __name__ == "__main__":
    unittest.main()
