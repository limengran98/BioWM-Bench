"""Resume M07 B07 batches while retaining the frozen M07 runner and outputs."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from . import m07_h100, s09_b07_checkpoint
from .m07_h100 import run as run_frozen
from .s02_benchmark import digest


def report(message, *, flush=False):
    print(message.replace("S09 B07 fold ", "M07 B07 fold ", 1), flush=flush)


def fit(output, model, window, labels, method, fold, seed, *, source):
    if (source, method) != ("M07", "B07"):
        raise ValueError("Only M07 B07 uses this training checkpoint")
    recipe = {
        "source": source, "lane": output.name,
        "run_spec": digest(output / "run-spec.json"),
        "runtime": digest(output / "runtime-lock.json"),
        "checkpoint_engine_sha256": digest(Path(s09_b07_checkpoint.__file__)),
    }
    checkpoint = output / f".fold-{fold}.B07.training.pt"
    with patch.object(s09_b07_checkpoint, "print", report, create=True):
        s09_b07_checkpoint.fit_b07(model, window, labels, fold, seed, checkpoint, recipe)


def run(manifest, output, method, baseline):
    if method != "B07":
        raise ValueError("Use the M07 B07 method for batch checkpoint recovery")
    try:
        with patch.object(m07_h100, "fit_iterative", partial(fit, output)):
            run_frozen(manifest, output, method, baseline)
    finally:
        for fold in range(1, 8):
            if ((output / f"fold-{fold}.metrics.json").is_file()
                    and (output / f"B07.fold-{fold}.pt").is_file()):
                (output / f".fold-{fold}.B07.training.pt").unlink(missing_ok=True)


def main():
    # Reuse the locked runner without changing the source digest of its protocol.
    with patch.object(m07_h100, "run", run):
        m07_h100.main()


if __name__ == "__main__":
    main()
