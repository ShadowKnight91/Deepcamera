"""Static check: every `self.NAME(...)` inside a class must resolve to a
method of that class, to something assigned to `self.NAME` in it, or to a
member of one of its base classes.

WHY. Job 63539936 died with
    AttributeError: 'CompositionalTrainer' object has no attribute '_flip_aug'
-- the call site was committed, the method body was not. That cost a queue
slot, ~50 min of data staging and a day of wall clock. This finds it in a
fifth of a second with no GPU, no diffusers, no data and no checkpoint, which
is why it runs in the sbatch's sanity block ahead of everything expensive.

Base classes are resolved for real when their module can be imported (so
nn.Module's `parameters` / `to` / `register_buffer` are known), and fall back
to a static allow-list when it cannot -- the check still works on a laptop
with nothing but the standard library installed.

Usage:  python selfcall_check.py FILE [FILE ...]      (exit 1 on any finding)
"""
import ast
import sys

# Used only when the real base class cannot be imported.
FALLBACK = {
    "parameters", "named_parameters", "buffers", "named_buffers", "children",
    "named_children", "modules", "named_modules", "state_dict",
    "load_state_dict", "register_buffer", "register_parameter", "to", "cuda",
    "cpu", "float", "half", "bfloat16", "train", "eval", "zero_grad",
    "requires_grad_", "apply", "add_module", "forward", "__call__",
}


def _base_members(cls: ast.ClassDef) -> set:
    """dir() of every base we can actually import, else the fallback set."""
    out, unresolved = set(), False
    ns = {}
    for mod, names in (("torch", ("torch",)), ("torch.nn", ("nn",)),
                       ("torch.utils.data", ("data",))):
        try:
            ns[names[0]] = __import__(mod, fromlist=["*"])
        except Exception:
            pass
    try:
        import torch.utils.data as _d
        ns["Dataset"] = _d.Dataset
    except Exception:
        pass
    for b in cls.bases:
        try:
            out |= set(dir(eval(compile(ast.Expression(b), "<b>", "eval"), dict(ns))))
        except Exception:
            unresolved = True
    if unresolved:
        out |= FALLBACK
    return out


def check(path: str):
    tree = ast.parse(open(path, encoding="utf-8").read())
    bad = []
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
        defined = {n.name for n in cls.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        defined |= _base_members(cls)
        # anything ever bound to self.X: instance attrs, callable submodules
        # (self.composer(...)), properties, the lot
        for n in ast.walk(cls):
            if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) \
                    and isinstance(n.value, ast.Name) and n.value.id == "self":
                defined.add(n.attr)
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Attribute) \
                    and isinstance(n.target.value, ast.Name) \
                    and n.target.value.id == "self":
                defined.add(n.target.attr)
        # class-level attributes (dataclass fields, constants, properties)
        for n in cls.body:
            targets = (n.targets if isinstance(n, ast.Assign)
                       else [n.target] if isinstance(n, ast.AnnAssign) else [])
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    defined.add(tgt.id)
        for n in ast.walk(cls):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and isinstance(n.func.value, ast.Name) \
                    and n.func.value.id == "self" and n.func.attr not in defined:
                bad.append((cls.name, n.func.attr, n.lineno))
    return bad


if __name__ == "__main__":
    ok = True
    for path in sys.argv[1:]:
        found = check(path)
        for cls, attr, line in found:
            ok = False
            print(f"{path}:{line}: {cls} calls self.{attr}() which is never "
                  f"defined or assigned in the class", file=sys.stderr)
        if not found:
            print(f"self-call check OK: {path}")
    sys.exit(0 if ok else 1)
