"""Deterministic small Qwen4 GGUF for numerical tests, not a trained model.

Usage: python tools/webgpu/qwen4_fixture.py /tmp/qwen4-fixture.gguf
Uses the public gguf package. IQ4_NL PLE rows exercise actual packed table IO;
other weights are F32 to isolate architecture errors from quantization error.
"""

import sys

import gguf
import numpy as np


def write_fixture(path):
    rng = np.random.default_rng(20261204)
    writer = gguf.GGUFWriter(path, "qwen4exp")
    values = {
        "block_count": 4,
        "context_length": 128,
        "embedding_length": 64,
        "vocab_size": 128,
        "attention.head_count": 2,
        "attention.head_count_kv": 1,
        "attention.key_length": 256,
        "attention.value_length": 256,
        "rope.dimension_count": 64,
        "expert_count": 4,
        "expert_used_count": 2,
        "expert_feed_forward_length": 64,
        "expert_shared_feed_forward_length": 64,
        "ssm.conv_kernel": 4,
        "ssm.state_size": 128,
        "ssm.group_count": 2,
        "ssm.time_step_rank": 4,
        "ssm.inner_size": 512,
        "full_attention_interval": 4,
        "hyper_connection.count": 4,
        "hyper_connection.low_rank": 16,
        "attention.indexer.head_count": 2,
        "attention.indexer.key_length": 128,
        "attention.indexer.top_k": 128,
        "ple.ngram_size": 3,
        "ple.heads_per_ngram": 1,
        "ple.conv_kernel": 4,
        "ple.eos_token_id": 0,
        "embedding_length_per_layer_input": 32,
    }
    for key, value in values.items():
        writer.add_uint32("qwen4exp." + key, value)
    writer.add_float32("qwen4exp.rope.freq_base", 10000000.0)
    writer.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    for key, value in {
        "rope.dimension_sections": [11, 11, 10, 0],
        "attention.recurrent_layers": [True, True, True, False],
        "attention.compress_ratios": [0, 0, 0, 4],
        "ple.layers": [1],
        "ple.head_offsets": [0, 31],
        "ple.head_vocab_sizes": [31, 37],
    }.items():
        if key in ("ple.head_offsets", "ple.head_vocab_sizes"):
            writer.add_key_value(
                "qwen4exp." + key,
                value,
                gguf.GGUFValueType.ARRAY,
                gguf.GGUFValueType.UINT64,
            )
        else:
            writer.add_array("qwen4exp." + key, value)
    writer.add_key_value(
        "qwen4exp.ple.layer_multipliers",
        [23703573157769, 20109073645365, 8052911324071],
        gguf.GGUFValueType.ARRAY,
        gguf.GGUFValueType.UINT64,
    )
    writer.add_tokenizer_model("none")

    def tensor(name, shape, norm=False):
        value = rng.normal(0, 0.08, shape).astype(np.float32)
        if norm:
            value += 1
        writer.add_tensor(name, value)

    tensor("token_embd.weight", (128, 64))
    tensor("output.weight", (128, 64))
    tensor("output_hc_norm.weight", (256,), True)
    tensor("output_hc_down.weight", (16, 256))
    tensor("output_hc_up.weight", (256, 16))
    raw = rng.integers(0, 256, (68, 18), dtype=np.uint8)
    raw[:, :2] = np.asarray([0.001], dtype="<f2").view(np.uint8)
    writer.add_tensor(
        "per_layer_token_embd.weight",
        raw,
        raw_dtype=gguf.GGMLQuantizationType.IQ4_NL,
    )
    for i in range(4):
        p = f"blk.{i}."
        for kind in ("attn", "ffn"):
            tensor(p + f"hc_{kind}_norm.weight", (256,), True)
            tensor(p + f"hc_{kind}_down.weight", (16, 256))
            tensor(p + f"hc_{kind}_up.weight", (256, 16))
            tensor(p + f"hc_{kind}_inject.weight", (4, 256))
        if i < 3:
            tensor(p + "attn_qkv.weight", (1024, 64))
            tensor(p + "attn_gate.weight", (512, 64))
            tensor(p + "ssm_beta.weight", (4, 64))
            tensor(p + "ssm_alpha.weight", (4, 64))
            tensor(p + "ssm_conv1d.weight", (1024, 4))
            writer.add_tensor(p + "ssm_a", -np.ones(4, np.float32))
            tensor(p + "ssm_dt.bias", (4,))
            tensor(p + "ssm_norm.weight", (128,), True)
            tensor(p + "ssm_out.weight", (64, 512))
        else:
            for name, shape in {
                "attn_q": (1024, 64),
                "attn_k": (256, 64),
                "attn_v": (256, 64),
                "attn_output": (64, 512),
                "indexer.q_proj": (256, 64),
                "indexer.k_proj": (128, 64),
            }.items():
                tensor(p + name + ".weight", shape)
            for name, width in [
                ("attn_q_norm", 256),
                ("attn_k_norm", 256),
                ("indexer.q_norm", 128),
                ("indexer.k_norm", 128),
            ]:
                tensor(p + name + ".weight", (width,), True)
        if i == 1:
            tensor(p + "ple_key.weight", (256, 64))
            tensor(p + "ple_value.weight", (64, 64))
            for kind in ("key", "query", "conv"):
                tensor(p + f"ple_norm_{kind}.weight", (256,), True)
            tensor(p + "ple_conv1d.weight", (256, 1, 4))
        tensor(p + "ffn_gate_inp.weight", (4, 64))
        for kind in ("gate", "up", "down"):
            tensor(p + f"ffn_{kind}_exps.weight", (4, 64, 64))
            tensor(p + f"ffn_{kind}_shexp.weight", (64, 64))
        tensor(p + "ffn_gate_inp_shexp.weight", (64,))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    write_fixture(sys.argv[1])
