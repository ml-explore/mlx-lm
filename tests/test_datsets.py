# Copyright © 2024 Apple Inc.

import json
import os
import tempfile
import types
import unittest
from unittest.mock import patch

from transformers import AutoTokenizer

from mlx_lm.tuner import datasets

HF_MODEL_PATH = "mlx-community/Qwen1.5-0.5B-Chat-4bit"


class TestHFSplits(unittest.TestCase):
    @patch("datasets.load_dataset")
    def test_validation_split(self, load_dataset):
        train = [{"text": "train"}]
        test = [{"text": "test"}]
        valid = [{"text": "valid"}]
        validation = [{"text": "validation"}]
        for splits, expected in (
            ({"valid": valid}, valid),
            ({"validation": validation}, validation),
            ({"valid": valid, "validation": validation}, valid),
            ({"validation": []}, []),
            ({}, []),
        ):
            with self.subTest(splits=splits):
                load_dataset.return_value = {"train": train, "test": test, **splits}
                result = datasets.load_hf_dataset(
                    "example", None, types.SimpleNamespace()
                )
                self.assertEqual([list(s) for s in result], [train, expected, test])
                if expected:
                    self.assertIsInstance(result[1], datasets.TextDataset)


class TestDatasets(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.test_dir_fid = tempfile.TemporaryDirectory()
        cls.test_dir = cls.test_dir_fid.name
        if not os.path.isdir(cls.test_dir):
            os.mkdir(cls.test_dir_fid.name)
        # Only one HF request
        AutoTokenizer.from_pretrained(HF_MODEL_PATH)

    @classmethod
    def tearDownClass(cls):
        cls.test_dir_fid.cleanup()

    def save_data(self, data):
        for ds in ["train", "valid"]:
            with open(os.path.join(self.test_dir, f"{ds}.jsonl"), "w") as fid:
                for l in data:
                    json.dump(l, fid)
                    fid.write("\n")

    def test_text(self):
        data = {"text": "This is an example for the model."}
        self.save_data(4 * [data])
        args = types.SimpleNamespace(train=True, test=False, data=self.test_dir)
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)
        train, valid, test = datasets.load_dataset(args, tokenizer)
        self.assertEqual(len(train), 4)
        self.assertEqual(len(valid), 4)
        self.assertEqual(len(test), 0)
        self.assertTrue(len(train[0]) > 0)
        self.assertTrue(len(valid[0]) > 0)
        self.assertTrue(isinstance(train, datasets.TextDataset))

    def test_completions(self):
        data = {"prompt": "What is the capital of France?", "completion": "Paris."}
        self.save_data(4 * [data])
        args = types.SimpleNamespace(train=True, test=False, data=self.test_dir)
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)
        train, valid, test = datasets.load_dataset(args, tokenizer)
        self.assertEqual(len(train), 4)
        self.assertEqual(len(valid), 4)
        self.assertEqual(len(test), 0)
        self.assertTrue(len(train[0]) > 0)
        self.assertTrue(len(valid[0]) > 0)
        self.assertTrue(isinstance(train, datasets.CompletionsDataset))

    def test_completions_mask_prompt(self):
        data = {"prompt": "What is the capital of France?", "completion": "Paris."}
        self.save_data(4 * [data])
        args = types.SimpleNamespace(
            train=True, test=False, data=self.test_dir, mask_prompt=True
        )
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)
        train, valid, test = datasets.load_dataset(args, tokenizer)
        self.assertEqual(len(train), 4)
        self.assertEqual(len(valid), 4)
        self.assertEqual(len(test), 0)
        expected_prompt_tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": data["prompt"]}],
            add_generation_prompt=True,
            return_dict=False,
        )
        expected_offset = len(expected_prompt_tokens)

        train_tokens, train_offset = train.process(train[0])
        valid_tokens, valid_offset = valid.process(valid[0])

        self.assertTrue(len(train_tokens) > 0)
        self.assertTrue(len(valid_tokens) > 0)
        self.assertEqual(train_offset, expected_offset)
        self.assertEqual(valid_offset, expected_offset)
        self.assertLess(train_offset, len(train_tokens))
        self.assertLess(valid_offset, len(valid_tokens))
        self.assertEqual(train_tokens[:train_offset], expected_prompt_tokens)
        self.assertEqual(valid_tokens[:valid_offset], expected_prompt_tokens)
        self.assertTrue(isinstance(train, datasets.CompletionsDataset))

    def test_chat(self):
        data = {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "How can I assistant you today."},
            ]
        }
        self.save_data(4 * [data])
        args = types.SimpleNamespace(train=True, test=False, data=self.test_dir)
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)
        train, valid, test = datasets.load_dataset(args, tokenizer)
        self.assertEqual(len(train), 4)
        self.assertEqual(len(valid), 4)
        self.assertEqual(len(test), 0)
        self.assertTrue(len(train[0]) > 0)
        self.assertTrue(len(valid[0]) > 0)
        self.assertTrue(isinstance(train, datasets.ChatDataset))

    def test_hf(self):
        hf_args = {
            "path": "FiscalNote/billsum",
            "prompt_feature": "text",
            "completion_feature": "summary",
            "train_split": "train[:2%]",
            "valid_split": "train[-2%:]",
        }
        args = types.SimpleNamespace(
            hf_dataset=hf_args,
            test=False,
            train=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_PATH, local_files_only=True)
        train, valid, test = datasets.load_dataset(args, tokenizer)
        self.assertTrue(len(train) > 0)
        self.assertTrue(len(train[0]) > 0)
        self.assertTrue(len(valid) > 0)
        self.assertTrue(len(valid[0]) > 0)
        self.assertEqual(len(test), 0)

        args = types.SimpleNamespace(
            hf_dataset=[hf_args, hf_args],
            test=False,
            train=True,
        )
        train_double, valid_double, test_double = datasets.load_dataset(args, tokenizer)
        self.assertEqual(2 * len(train), len(train_double))
        self.assertEqual(2 * len(valid), len(valid_double))
        self.assertEqual(2 * len(test), len(test_double))


if __name__ == "__main__":
    unittest.main()
