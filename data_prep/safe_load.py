"""Load HW-NAS-Bench pickle allowing only numpy array reconstruction globals."""
import pickle, sys
import numpy as np

ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
}

class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        if name in ("_reconstruct", "scalar"):
            import importlib
            try:
                m = importlib.import_module("numpy._core.multiarray")
            except ImportError:
                m = importlib.import_module("numpy.core.multiarray")
            return getattr(m, name)
        return getattr(np, name)

def load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()

if __name__ == "__main__":
    d = load(sys.argv[1])
    def show(x, pre="", depth=0):
        if isinstance(x, dict):
            ks = list(x)
            print(f"{pre}dict[{len(ks)}] keys sample: {ks[:8]}")
            if depth < 4:
                for k in ks[:3]:
                    show(x[k], pre + f"  [{k!r}] ", depth + 1)
        elif isinstance(x, (list, tuple)):
            print(f"{pre}{type(x).__name__}[{len(x)}] first: {str(x[:3])[:200]}")
        elif isinstance(x, np.ndarray):
            print(f"{pre}ndarray {x.shape} {x.dtype} first: {x.ravel()[:5]}")
        else:
            print(f"{pre}{type(x).__name__}: {str(x)[:120]}")
    show(d)
