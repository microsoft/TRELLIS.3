"""Opt-in inference; importing this package does not load models or CUDA."""

__all__ = ["Trellis3ShapeToolkit", "PreparedShapeImages"]


def __getattr__(name):
    if name in __all__:
        from . import shape_toolkit

        return getattr(shape_toolkit, name)
    raise AttributeError(name)
