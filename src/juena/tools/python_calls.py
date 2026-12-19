"""Follow one direct Python call from a named function to its imported definition.

For example, given `from .lib import calculate as run`, follow `run(q)` to
`calculate` in lib.py. Leave uncertain bindings and dynamic calls unresolved.
"""

import ast
import re

from juena.tools.source_files import IndexedSource

FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
NEW_SCOPES = (*FUNCTIONS, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def read_module(source, file):
    text = source.read(file)
    if text is None:
        return None
    try:
        return ast.parse(text), text.split("\n")
    except (SyntaxError, RecursionError, ValueError):
        return None


def direct_calls(node):
    """A call inside a nested function belongs to that function."""
    if isinstance(node, NEW_SCOPES):
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from direct_calls(child)


def imported_file(source, file, statement):
    """Resolve sibling imports and imports rooted in the caller's own package."""
    if not statement.module:
        return None
    parts = statement.module.split(".")
    if statement.level == 1:
        parent = file.parent
    elif statement.level == 0:
        packages = [p for p in file.parents if p.name == parts[0] and source.file_id(p / "__init__.py")]
        if len(packages) != 1:
            return None
        parent = packages[0].parent
    else:
        return None
    return parent.joinpath(*parts).with_suffix(".py")


def other_binding(tree, name, original):
    """Even a function parameter with the same name can hide an import."""
    for node in ast.walk(tree):
        if node is original:
            continue
        if isinstance(node, ast.alias) and (node.asname or node.name.split(".")[0]) in (name, "*"):
            return True
        if isinstance(node, ast.Name) and node.id == name and not isinstance(node.ctx, ast.Load):
            return True
        if isinstance(node, ast.arg) and node.arg == name:
            return True
        if isinstance(node, (*FUNCTIONS, ast.ClassDef, ast.ExceptHandler, ast.MatchAs)) and node.name == name:
            return True
    return False


def callers(tree):
    for node in tree.body:
        if isinstance(node, FUNCTIONS):
            yield node.name, node
        if isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, FUNCTIONS):
                    yield f"{node.name}.{method.name}", method


def imported_calls(tree, caller):
    """Pair calls such as run(q) with a single unambiguous import."""
    imports = {}
    for statement in tree.body:
        if isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                imports[alias.asname or alias.name] = (statement, alias)

    for statement in caller.body:
        for call in direct_calls(statement):
            name = call.func.id
            if name in imports:
                binding, alias = imports[name]
                if not other_binding(tree, name, alias):
                    yield call, binding, alias.name


def find_target(source, file, binding, symbol, targets):
    """Follow the import only when the other file has one clear definition."""
    target = imported_file(source, file, binding)
    if target is None or target == file:
        return None
    if target not in targets:
        if len(targets) >= 5:
            return None
        targets[target] = read_module(source, target)
    if targets[target] is None:
        return None

    module, lines = targets[target]
    functions = [node for node in module.body if isinstance(node, FUNCTIONS) and node.name == symbol]
    if len(functions) != 1:
        return None
    function = functions[0]
    if other_binding(module, symbol, function):
        return None
    return target, function, lines


def call_candidates(source: IndexedSource, files, question: str, caller: str) -> list[dict]:
    """Check both ends of the call. Read at most five imported files per request."""
    targets = {}
    records = []
    for file, language in files:
        if language != "python" or file.suffix != ".py":
            continue
        module = read_module(source, file)
        if not module:
            continue
        tree, lines = module
        for name, function in callers(tree):
            if caller and name != caller:
                continue
            if not caller and not re.search(rf"(?<![\w.]){re.escape(name)}\b", question):
                continue
            for call, binding, symbol in imported_calls(tree, function):
                match = find_target(source, file, binding, symbol, targets)
                if match is None:
                    continue
                target, callee, target_lines = match
                records.append({
                    "finding": f"{name} directly calls {symbol} via {ast.unparse(call)[:200]}",
                    "caller": name,
                    "caller_path": source.citation_path(file),
                    "caller_line": function.lineno,
                    "import_line": binding.lineno,
                    "binding": ast.unparse(binding)[:240],
                    "call_line": call.lineno,
                    "call": lines[call.lineno - 1][:240],
                    "symbol": symbol,
                    "path": source.citation_path(target),
                    "revision": source.revision,
                    "start_line": callee.lineno,
                    "content": target_lines[callee.lineno - 1][:240],
                    "purpose": (ast.get_docstring(callee) or "").partition("\n")[0][:160],
                })
                if len(records) == 8:
                    return records
    return records
