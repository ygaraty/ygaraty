"""Base model-family contract and shared packed quant set."""

from dataclasses import dataclass

PACKED = {
    "Q4_0",
    "IQ4_NL",
    "F32",
    "F16",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q8_0",
}  # what the WebGPU matrix kernels decode


def finding(level, message):
    return dict(level=level, message=message)


@dataclass(frozen=True)
class Family:
    name: str
    stage_module: str

    def check(self, config, header):  # -> list of findings
        raise NotImplementedError

    def geometry(self, config, header):
        raise NotImplementedError

    def layer_bytes(self, header):
        layers = int(header.get("block_count"))
        sizes = [0] * layers
        for name, t in header.tensors.items():
            if name.startswith("blk."):
                index = int(name.split(".")[1])
                if index < layers:
                    sizes[index] += t.nbytes
        return sizes

    def endpoint_bytes(self, header):
        t = header.tensors
        embedding = t["token_embd.weight"].nbytes
        output = (
            t["output.weight"].nbytes if "output.weight" in t else embedding
        )  # tied: stored again on the last stage
        return dict(
            embedding=embedding,
            output=output,
            output_norm=t["output_norm.weight"].nbytes,
        )
