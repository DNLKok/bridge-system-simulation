"""Compatibility loader for competitive reopening rules."""

from .systems import _load_builtin_module


def build_rules():
    module = _load_builtin_module("family-one-rebids")
    return list(module.rules), list(module.public_signals), set(module.simulation_preserve_opponents)
