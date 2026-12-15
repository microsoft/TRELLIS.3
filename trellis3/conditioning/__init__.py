"""CPU preprocessing, transport types and frozen multimodal encoders.

Qwen/DINO modules own their CPU preprocessors and frozen extractors; extractor
coordinates both branches. Model weights are loaded only when an extractor is
constructed, not when a data worker imports CPU preprocessing or transport types.
"""
