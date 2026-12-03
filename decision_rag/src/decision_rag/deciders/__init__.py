"""Decision models behind one interface (see base.py). Pick one in config.yaml under `decider`."""
from .base import (BinaryRequest, Candidate, ChoiceRequest, DecisionModel, Result, SharedChoiceRequest, Usage, render,
                   render_options)

BACKENDS = {
    "pplx": ("decision_rag.deciders.pplx", "PplxDecider"),
    "jev": ("decision_rag.deciders.jev", "JevDecider"),
    "fake": ("decision_rag.deciders.fake", "FakeDecider"),
}


def load_decider(cfg, **overrides) -> DecisionModel:
    """The backend named by cfg["decider"]["backend"], built with its settings block (cfg["decider"][backend])."""
    import importlib
    d = cfg["decider"]
    name = overrides.pop("backend", d["backend"])
    if name not in BACKENDS:
        raise ValueError(f"unknown decider {name!r}; choose from {sorted(BACKENDS)}")
    module, cls = BACKENDS[name]
    settings = {**(d.get(name) or {}), **overrides}
    return getattr(importlib.import_module(module), cls)(**settings)


__all__ = ["BinaryRequest", "Candidate", "ChoiceRequest", "DecisionModel", "Result", "SharedChoiceRequest", "Usage",
           "render", "render_options", "load_decider", "BACKENDS"]
