"""Settings from config.toml (beside the current folder, or given with --config)."""
import copy
import os
import tomllib

DEFAULT = dict(
    llm=dict(provider="ollama", base_url="http://localhost:11434", model="qwen2.5:3b", temperature=0.7, timeout_s=120),
    olvaso=dict(seed=1, language="en", max_quiet_ticks=240),
    log=dict(folder="runs"),
    bridge=dict(candidates=3, instructions="en", weight_form=0.4, weight_shift=0.3, weight_distress=0.3),
)


def load(path=None):
    cfg = copy.deepcopy(DEFAULT)
    path = path or ("config.toml" if os.path.exists("config.toml") else None)
    if path:
        with open(path, "rb") as f:
            for sec, vals in tomllib.load(f).items():
                cfg.setdefault(sec, {}).update(vals)
    return cfg
