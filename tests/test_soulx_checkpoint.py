from io import BytesIO
import pickle
import unittest
import zipfile

from voice_demo.soulx_checkpoint import checkpoint_inventory, llm_layout, llm_weights


class SoulXCheckpointTests(unittest.TestCase):
    def test_reads_stored_metadata_without_deserializing(self):
        package = BytesIO()
        with zipfile.ZipFile(package, "w") as archive:
            archive.writestr("checkpoint/data.pkl", pickle.dumps({"glm_tokenizer.conv1.weight": 1,
                                                                   "audio_projector.linear1.bias": 2}))
        names, byte_count = checkpoint_inventory(package.getvalue())
        self.assertEqual(names, {"glm_tokenizer.conv1.weight", "audio_projector.linear1.bias"})
        self.assertGreater(byte_count, 0)

    def test_rejects_non_zip(self):
        with self.assertRaises(ValueError):
            checkpoint_inventory(b"unsupported checkpoint")

    def test_rejects_incomplete_lora_pair(self):
        with self.assertRaisesRegex(ValueError, "Incomplete LoRA"):
            llm_layout(["llm.base_model.model.q.base_layer.weight", "llm.base_model.model.q.lora_A.default.weight"])

    def test_merges_lora_without_changing_other_weights(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is optional")
        inputs = {"llm.base_model.model.q.base_layer.weight": torch.ones(2, 2),
                  "llm.base_model.model.q.lora_A.default.weight": torch.tensor([[1., 2.]]),
                  "llm.base_model.model.q.lora_B.default.weight": torch.tensor([[3.], [4.]]),
                  "llm.base_model.model.norm.weight": torch.ones(2)}
        merged = llm_weights(inputs, lora_rank=1, lora_alpha=2)
        torch.testing.assert_close(merged["q.weight"], torch.tensor([[7., 13.], [9., 17.]]))
        self.assertIs(merged["norm.weight"], inputs["llm.base_model.model.norm.weight"])
