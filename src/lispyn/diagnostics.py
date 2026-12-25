"""Optional hardware probing and reader-only Hy analysis."""
import os
import platform
from collections import Counter

from .compiler import LispynError, check_source


def hardware():
    result = dict(cpu=platform.processor() or platform.machine(), threads=os.cpu_count(),
                  ram_bytes=None, cuda=False, mps=False, gpus=[], device="cpu")
    try:
        result["ram_bytes"] = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        pass
    try:
        import torch
        from .devices import resolve_device
        result.update(cuda=torch.cuda.is_available(), device=str(resolve_device("auto")),
                      mps=bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()))
        for i in range(torch.cuda.device_count()):
            gpu = torch.cuda.get_device_properties(i)
            result["gpus"].append(dict(name=gpu.name, vram_bytes=gpu.total_memory))
        result["amp"] = torch.amp.autocast_mode.is_autocast_available(result["device"].split(":")[0])
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        result["probe_note"] = str(exc)
    return result


def _forms(path):
    import hy
    return list(hy.read_many(check_source(path).read_text(encoding="utf-8")))


def warnings(path):
    from hy.models import Expression, Symbol
    calls, symbols, params, issues = {}, Counter(), {}, []

    def walk(node):
        if isinstance(node, Symbol):
            symbols[str(node)] += 1
        if isinstance(node, Expression) and node:
            head = str(node[0])
            if head in ("quote", "quasiquote", "require", "import"):
                return
            if isinstance(node[0], Expression) and node[0]:
                head = str(node[0][-1])
            calls.setdefault(head.lstrip(".").replace("_", "-"), node.start_line)
            if head == "experiment-params":
                for binding in node[1:]:
                    if isinstance(binding, Expression) and len(binding) >= 3 and str(binding[0]) == "setv":
                        for key in binding[1::2]:
                            params[str(key)] = binding.start_line
            if head == "assert-disjoint" and len(node) >= 3 and node[1] == node[2]:
                issues.append(("LP102", node.start_line, "Same expression on both sides of split check"))
        if isinstance(node, tuple):
            for child in node:
                walk(child)

    for form in _forms(path):
        walk(form)
    for code, triggers, guards, message in [
        ("LP101", {"deftrain-step", "train-for", "train-until", "randn", "rand"},
         {"with-seed", "with-torch-seed", "manual-seed", "seed"}, "No explicit seed detected"),
        ("LP103", {"no-grad", "with-no-grad"}, {"eval", "with-eval", "defeval-step"},
         "Check evaluation mode during inference"),
        ("LP104", {"backward"}, {"zero-grad", "with-clean-gradients", "optimizer-step"},
         "No gradient reset detected"),
        ("LP107", {"train-for", "train-until", "train-accumulating"},
         {"save-training-state", "save-model", "save"}, "No checkpoint save detected"),
    ]:
        hits = triggers.intersection(calls)
        if hits and not guards.intersection(calls):
            issues.append((code, min(calls[h] for h in hits), message))
    for name, line in params.items():
        if symbols[name] == 1:
            issues.append(("LP106", line, f"Possibly unused parameter {name}"))
    return [dict(code=c, line=n, message=m) for c, n, m in sorted(issues, key=lambda x: x[1])]


def inspect_network(path):
    """Read literal declarations only. Never import or run the user's program."""
    from hy.models import Expression, Integer, Float, Symbol, Keyword, List
    from .network import make_network

    def literal(node):
        if isinstance(node, (Expression, List)):
            return [literal(x) for x in node]
        if isinstance(node, Integer):
            return int(node)
        if isinstance(node, Float):
            return float(node)
        if isinstance(node, Keyword):
            return ":" + node.name
        if isinstance(node, Symbol):
            return str(node)
        raise LispynError(f"Expected a literal at line {node.start_line}")

    result = []
    for form in _forms(path):
        if not isinstance(form, Expression) or not form or str(form[0]) != "defnetwork":
            continue
        if len(form) < 4:
            raise LispynError(f"Missing network layers at line {form.start_line}")
        import torch
        try:
            with torch.device("meta"):
                model = make_network(literal(form[2]), [literal(x) for x in form[3:]])
        except (ValueError, TypeError, RuntimeError) as exc:
            raise LispynError(f"LP105 {path}:{form.start_line}: {exc}") from exc
        layers = [dict(row, parameters=sum(p.numel() for p in module.parameters()))
                  for row, module in zip(model.network_shapes, model)]
        result.append(dict(name=str(form[1]), layers=layers,
                           parameters=sum(p.numel() for p in model.parameters()),
                           parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters())))
    if not result:
        raise LispynError("Expected a top-level defnetwork declaration")
    return result
