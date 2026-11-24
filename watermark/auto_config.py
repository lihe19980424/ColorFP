"""Configuration factory for the extracted ColorFP implementations."""
import importlib

CONFIG_MAPPING_NAMES = {
    "ColorFP": "watermark.colorfp.ColorFPConfig",
    "ColorFPPrefix": "watermark.colorfp_prefix.ColorFPPrefixConfig",
    "ColorFPFlexible": "watermark.colorfp_prefix.ColorFPFlexibleConfig",
}

def config_name_from_alg_name(name):
    if name not in CONFIG_MAPPING_NAMES:
        raise ValueError(f"Invalid algorithm name: {name}")
    return CONFIG_MAPPING_NAMES[name]

class AutoConfig:
    @classmethod
    def load(cls, algorithm_name, transformers_config, algorithm_config_path=None, **kwargs):
        module, name = config_name_from_alg_name(algorithm_name).rsplit(".", 1)
        return getattr(importlib.import_module(module), name)(
            algorithm_config_path, transformers_config, **kwargs)
