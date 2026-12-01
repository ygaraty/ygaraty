from ygaraty.compiler import packed_matvec


def test_only_offer_packed_projections_present_in_the_assigned_stage():
    manifest = {
        "plan": {"family": "qwen35"},
        "config": {"hidden": 4096, "intermediate": 12288},
        "layers": [{"tensors": {"attn_q.weight": {"kind": "Q4_0"},
                                "ffn_down.weight": {"kind": "Q8_0"}}}],
    }
    assert packed_matvec.pruned_qwen_kernels(manifest) == {
        "q4QueryShader": packed_matvec.render_q4_0_query()
    }
    assert not packed_matvec.pruned_qwen_kernels(dict(manifest, plan=None))
    assert not packed_matvec.pruned_qwen_kernels(dict(manifest, config={"hidden": 1024}))
    assert not packed_matvec.pruned_qwen_kernels(dict(manifest, layers=[]))


def test_attention_group_is_an_image_choice_for_eligible_packed_weights():
    tensors = {f"attn_{name}.weight": {"kind": "Q4_0"} for name in ("k", "v", "output")}
    manifest = {"plan": {"family": "qwen35"}, "config": {"hidden": 4096, "intermediate": 12288},
                "layers": [{"type": "full", "tensors": tensors}]}
    assert not packed_matvec.pruned_qwen_kernels(manifest)
    assert set(packed_matvec.pruned_qwen_kernels(manifest, attention_group=True)) == {
        "q4AttentionKvShader", "q4AttentionOutShader"
    }
    tensors["attn_v.weight"]["kind"] = "Q8_0"
    assert set(packed_matvec.pruned_qwen_kernels(manifest, attention_group=True)) == {"q4AttentionOutShader"}


def test_batched_gate_up_requires_an_opt_in_and_two_packed_matrices():
    tensors = {name: {"kind": "Q4_0"} for name in ("ffn_gate.weight", "ffn_up.weight")}
    manifest = {"plan": {"family": "qwen35"}, "config": {"hidden": 4096, "intermediate": 12288},
                "layers": [{"tensors": tensors}]}
    field = "q4PrefillGateUpShader"
    assert field not in packed_matvec.pruned_qwen_kernels(manifest)
    assert packed_matvec.pruned_qwen_kernels(manifest, prefill_gate_up=True)[field] == packed_matvec.render_q4_0_prefill_gate_up()
    tensors["ffn_gate.weight"]["kind"] = "Q8_0"
    assert field not in packed_matvec.pruned_qwen_kernels(manifest, prefill_gate_up=True)


def test_batched_down_requires_eligible_weights_and_explicit_selection():
    tensors = {"ffn_down.weight": {"kind": "Q4_0"}}
    manifest = {"plan": {"family": "qwen35"}, "config": {"hidden": 4096, "intermediate": 12288},
                "layers": [{"tensors": tensors}]}
    field = "q4PrefillDownShader"
    assert field not in packed_matvec.pruned_qwen_kernels(manifest)
    assert packed_matvec.pruned_qwen_kernels(manifest, prefill_down=True)[field] == packed_matvec.render_q4_0_prefill_down()
    tensors["ffn_down.weight"]["kind"] = "Q8_0"
    assert field not in packed_matvec.pruned_qwen_kernels(manifest, prefill_down=True)
