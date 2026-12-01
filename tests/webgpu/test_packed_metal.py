from ygaraty.compiler import packed_metal, packed_stage


def test_s5_decode_head_keeps_prefill_projection():
    chunk = dict(
        file="vocab", kind="Q6_K", shape=[4, 2560], row_bytes=2100, first=0
    )
    manifest = dict(
        config=dict(hidden=2560, intermediate=9216),
        layers=[],
        plan=dict(submit_token_layers=64),
        head=dict(norm=dict(file="norm"), chunks=[chunk], vocab=4),
    )
    data = dict(
        stages=[dict(fixture=dict(max_positions=8, max_tokens=2))],
        selftest=dict(f16="half", cases=[]),
        files={
            k: dict(length=n, sha256="0" * 64)
            for k, n in [("vocab", 8400), ("norm", 10240)]
        },
    )
    image = packed_stage.compile_stage(
        data, manifest, {"s5_q6_head": "s5_q6_head"}, 80
    )
    packed_metal.link(image, {})
    decode, prefill = image["programs"]

    def projection(program):
        binding = program[-1]["commands"][-2][0]
        shader = image["bindings"][binding][0]
        return image["shaders"][shader]["entry"]

    assert projection(decode) == "s5_q6_head"
    assert projection(prefill) != "s5_q6_head"
    conversion = image["shaders"][0]["source"]
    assert "i < 10u" in conversion
