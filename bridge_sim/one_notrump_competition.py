"""Compatibility loader for the one-notrump competition module."""

from .systems import _load_builtin_module


def build_rules():
    module = _load_builtin_module("one-notrump-competition")
    return list(module.rules), list(module.public_signals), set(module.simulation_preserve_opponents)
