"""`edpi` command line: one sub-command per workflow step.

    edpi simulate-dataset   step 1  simulated image-mask pairs for training
    edpi train-unet         step 1  train the U-Net                      (extra: seg)
    edpi train-deeplab      step 1  train DeepLabV3-ResNet50             (extra: seg)
    edpi extract            step 2  raw frames -> spots (blobs)          (extra: seg)
    edpi center             step 3  centre spots on the direct beam
    edpi index              step 4  index frames from the unit cell

Run `edpi <command> --help` for the options of a command.
"""
from __future__ import annotations

import sys

from . import __version__

COMMANDS = {
    "simulate-dataset": ("segmentation.dataset", "main", ()),
    "train-unet": ("segmentation.train", "main_unet", ("torch",)),
    "train-deeplab": ("segmentation.train", "main_deeplab", ("torch", "torchvision")),
    "extract": ("blobs.extract", "main", ()),
    "center": ("blobs.center", "main", ()),
    "index": ("indexing.cli", "main", ()),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    if argv[0] in ("-V", "--version"):
        print(f"ed-pattern-indexer {__version__}")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        sys.exit(f"error: unknown command '{cmd}'. Choose from: {', '.join(COMMANDS)}")
    module, func, needs = COMMANDS[cmd]
    if needs and not any(h in rest for h in ("-h", "--help")):
        from ._extras import require
        require(*needs)
    import importlib
    try:
        mod = importlib.import_module(f"{__package__}.{module}")
    except ImportError as e:                       # help requested without the extra installed
        sys.exit(f"error: '{cmd}' needs an optional dependency that is not installed ({e.name}).\n"
                 f"       Install it with:  pip install \"ed-pattern-indexer[seg]\"")
    getattr(mod, func)(rest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
