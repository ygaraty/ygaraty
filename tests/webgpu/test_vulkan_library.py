import gzip
import json

import pytest

from ygaraty.compiler import vulkan_library as library


def test_admission_bound_and_module_selection():
    template = library.CONVERSION.read_text()
    with gzip.open(library.LIBRARY, "rt") as file:
        catalog = json.load(file)
    reference = catalog["modules"][library.source_key(template)]
    offset = catalog["pairs_word"]
    assert reference["spirv"][offset] == library.REFERENCE_PAIRS
    for pairs in (3, 4096, library.REFERENCE_PAIRS):
        shader = template.replace("{{pairs}}", str(pairs))
        image = {"f16": {"bytes": pairs * 8}, "shaders": [shader]}
        library.link(image)
        (module,) = image["shaders"]
        words = module["spirv"]
        assert image["target"] == "vulkan"
        assert words[offset] == pairs
        assert words[:offset] == reference["spirv"][:offset]
        assert words[offset + 1 :] == reference["spirv"][offset + 1 :]


def test_changed_shader_requires_new_library():
    image = {"f16": {"bytes": 16}, "shaders": ["unpackaged kernel"]}
    with pytest.raises(ValueError, match="No packaged SPIR-V"):
        library.link(image)
