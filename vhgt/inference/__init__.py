"""Inference engine with KV cache and N-gram caching."""

from vhgt.inference.kv_cache import KVCache
from vhgt.inference.ngram_cache import NgramPatternCache


def __getattr__(name):
    if name == "VHGTInferenceEngine":
        from vhgt.inference.engine import VHGTInferenceEngine
        return VHGTInferenceEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["KVCache", "NgramPatternCache", "VHGTInferenceEngine"]
