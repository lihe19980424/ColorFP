"""MarkLLM-compatible factory for the extracted ColorFP implementations."""
import importlib

WATERMARK_MAPPING_NAMES = {
    "ColorFP": "watermark.colorfp.ColorFP",
    "ColorFPPrefix": "watermark.colorfp_prefix.ColorFPPrefix",
    "ColorFPFlexible": "watermark.colorfp_prefix.ColorFPFlexible",
}

def watermark_name_from_alg_name(name):
    return WATERMARK_MAPPING_NAMES.get(name)

class AutoWatermark:
    @staticmethod
    def load(algorithm_name, algorithm_config=None, transformers_config=None, **kwargs):
        path = WATERMARK_MAPPING_NAMES[algorithm_name]
        module, name = path.rsplit(".", 1)
        return getattr(importlib.import_module(module), name)(
            algorithm_config, transformers_config, **kwargs)
