"""Where inputs and outputs live (override the root with CAB_HOME)."""
from __future__ import annotations

import glob
import os

ROOT = os.environ.get("CAB_HOME", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INSTANCES = os.path.join(ROOT, "data", "instances")
DATASETS = os.path.join(ROOT, "data", "datasets")
LABELS = os.path.join(ROOT, "data", "labels")      # expert-iteration labels
RUNS = os.path.join(ROOT, "runs")                  # LA, oracle and greedy runs
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")

FIT, VAL, TEST = range(1, 20), range(20, 22), range(22, 26)
SPLITS = {"fit": FIT, "val": VAL, "test": TEST}
MIXED = ("pmix", "mix")


def seed_of(name: str) -> int:
    """'RshortCfewTnone_12' or 'RshortCfewTnone_12__pmix' -> 12."""
    return int(name.split("__")[0].rsplit("_", 1)[1])


def family_of(name: str) -> str:
    return name.split("__")[0].rsplit("_", 1)[0]


def route_files(group: str, split: str | None = None) -> list[str]:
    """Instance files of a route group, optionally restricted to a split.

    group: "base", an OAT tag (e.g. "kw150"), or a mixed variant ("pmix", "mix").
    split: "fit" / "val" / "test" by route seed (mixed routes are stored by split).
    """
    if group in MIXED:
        splits = [split] if split else ["train", "val", "test"]
        splits = ["train" if s == "fit" else s for s in splits]
        files = [f for s in splits
                 for f in glob.glob(os.path.join(INSTANCES, "mixed", s, group, "*.json"))]
    else:
        sub = "base" if group == "base" else os.path.join("oat", group)
        files = glob.glob(os.path.join(INSTANCES, sub, "*.json"))
        if split:
            files = [f for f in files if seed_of(name_of(f)) in SPLITS[split]]
    return sorted(files)


def name_of(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def la_dir(group: str) -> str:
    return os.path.join(RUNS, "la", group)


def oracle_dir(group: str) -> str:
    return os.path.join(RUNS, "oracle", group)
