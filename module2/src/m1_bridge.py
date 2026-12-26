"""The only place where Module 2 touches Module 1's code.

Module 1 owns the prompt template and the tokenisation / label masking used in
training. Module 2 imports those two functions instead of keeping its own copy,
so evaluation can never drift from training (Module 1 design decision: "the same
prompt template is used in training and evaluation").
"""
import os
import sys
from types import SimpleNamespace

from utils import ROOT

DEFAULT_M1_ROOT = os.path.normpath(os.path.join(ROOT, "..", "module1"))


class Module1NotFound(RuntimeError):
    pass


def load_m1(m1_root=None):
    """Return SimpleNamespace(root, make_prompt, tokenize_example, prompt_template)."""
    root = os.path.abspath(m1_root or os.environ.get("MODULE1_ROOT") or DEFAULT_M1_ROOT)
    src = os.path.join(root, "src")
    needed = [os.path.join(src, n) for n in ("data_prep.py", "train.py")]
    if not all(os.path.isfile(p) for p in needed):
        raise Module1NotFound(
            "Module 1 code not found at %s. Put module1/ next to module2/, or set "
            "m1_root in the config / the MODULE1_ROOT environment variable." % root)
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        import data_prep
        import train as m1_train
    except ImportError as exc:
        raise Module1NotFound("Module 1 found at %s but could not be imported: %s" % (root, exc))
    template = data_prep.make_prompt("{question}")
    return SimpleNamespace(root=root, make_prompt=data_prep.make_prompt,
                           tokenize_example=m1_train.tokenize_example,
                           prompt_template=template)
