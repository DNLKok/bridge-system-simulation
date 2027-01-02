"""Compatibility loader for competitive reopening rules."""

from pathlib import Path

from .systems import load_module


def build_rules():
    module = load_module(
        Path(__file__).resolve().parent.parent / "systems/modules/family-one-rebids.toml"
    )
    return list(module.rules), list(module.public_signals), set(module.simulation_preserve_opponents)
