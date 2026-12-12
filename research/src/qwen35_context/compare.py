"""Compare the exact final-prompt vocabulary vectors from reference.cpp and Tape."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(directory):
    ref = np.fromfile(directory / "ref.bin", dtype="<f4").astype("float64")
    tape = np.fromfile(directory / "tape.bin", dtype="<f4").astype("float64")
    if not ref.size or ref.shape != tape.shape or not (np.isfinite(ref).all() and np.isfinite(tape).all()):
        raise ValueError("Missing or invalid full-vocabulary logits")
    reference = (directory / "reference.out").read_text().splitlines()
    ref_ids = [int(token) for token in reference[1].split()]
    ids = json.loads((directory / "tape.out").read_text())["tokens"]
    delta = ref - tape
    cosine = float(ref @ tape / (np.linalg.norm(ref) * np.linalg.norm(tape)))
    rms = float(np.sqrt(np.mean(delta**2)))
    answer = "\n".join(reference[2:]).split("<|im_end|>", 1)[0].strip().lower()
    # Ignore post-EOS continuation when grading the user-visible answer.
    stop = ref_ids.index(248046) + 1 if 248046 in ref_ids else len(ref_ids)
    retrieves = answer.rstrip(".") == "purple" and ids[:stop] == ref_ids[:stop]
    same_top = int(ref.argmax()) == int(tape.argmax()) == ref_ids[0] == ids[0]
    return dict(vocabulary=ref.size, cosine=cosine, rms=rms, max_abs=float(np.max(abs(delta))),
                reference_ids=ref_ids, tape_ids=ids, top1_matches=same_top,
                retrieves=retrieves, all_ids_match=ids == ref_ids,
                passes=retrieves and same_top and rms <= 0.1 and cosine >= 0.999)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = compare(parser.parse_args().directory)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passes"] else 1)
