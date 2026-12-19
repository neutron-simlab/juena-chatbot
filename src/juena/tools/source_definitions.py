"""Find where a name is declared and check it in the indexed copy of the file."""

import ast
import re
from pathlib import PurePosixPath

from juena_rag.parsers import Definition, outline

from juena.tools.source_files import IndexedSource

LANGUAGES = {"python", "c", "cpp", "fortran"}
# Accept short scientific names like Fq and C++ names like Sphere::volume.
IDENTIFIER = re.compile(r"[A-Za-z_]\w*(?:(?:\.|::)[A-Za-z_]\w*)*")


def lookup_names(question: str, requested: str) -> list[str]:
    """Keep a supplied name separate so unrelated words cannot make it look unique."""
    if requested:
        if "::" in requested:
            # C++ methods may be defined inside their class or separately.
            return [requested, requested.replace("::", ".")]
        return [requested]
    words = [word for word in IDENTIFIER.findall(question) if 3 <= len(word) <= 512]
    names = list(dict.fromkeys(words))
    # Give Job.step priority over a common word like 'calculate'.
    ordered = sorted(names, key=lambda name: "." in name or "::" in name, reverse=True)
    return ordered[:8]


def python_declarations(tree, parent=()):
    """Keep the first line of the docstring to help distinguish similar methods."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            path = (*parent, node.name)
            declaration = Definition(node.lineno, node.end_lineno or node.lineno, path)
            description = (ast.get_docstring(node) or "").partition("\n")[0]
            yield declaration, description
            yield from python_declarations(node, path)
        else:
            yield from python_declarations(node, parent)


def declarations(text, language):
    if language == "python":
        try:
            yield from python_declarations(ast.parse(text))
        except (SyntaxError, RecursionError, ValueError):
            return
    else:
        for declaration in outline(language, text):
            yield declaration, ""


def matches_name(declaration, language, requested):
    names = (declaration.dotted, declaration.name)
    if language == "fortran":
        return any(requested.casefold() == name.casefold() for name in names)
    if language == "cpp":
        return any(requested.replace("::", ".") == name.replace("::", ".") for name in names)
    return requested in names


def definition_candidates(source: IndexedSource, files, question: str, requested: str) -> list[dict]:
    """Read actual declarations. A search result alone is only a suggestion of where to look."""
    records = []
    for file, language in files:
        text = source.read(file)
        if not text:
            continue
        lines = text.split("\n")
        for declaration, purpose in declarations(text, language):
            if requested and not matches_name(declaration, language, requested):
                continue
            first = declaration.start_line
            last = declaration.end_line
            # A C declaration may start with "static" and list one parameter per line.
            # Keep a bounded excerpt, including the full parameter list when it fits.
            excerpt = "\n".join(lines[first - 1 : min(last, first + 11)])[:480]
            records.append({
                "path": source.citation_path(file),
                "revision": source.revision,
                "language": language,
                "symbol": declaration.dotted,
                "start_line": first,
                "end_line": last,
                "content": excerpt,
                "purpose": purpose[:160],
            })

    if requested:
        # They all have the same name. Preserve the order of the files.
        return records[:32]

    terms = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
    names = set(lookup_names(question, requested))

    def relevance(record):
        symbol = record["symbol"]
        score = 0
        for term in terms:
            if term in symbol.lower():
                score += 2
            if term in record["purpose"].lower():
                score += 1
        return symbol in names, score

    return sorted(records, key=relevance, reverse=True)[:32]


def confirmed_definition(source: IndexedSource, hit, record: dict) -> bool:
    """Both the table and the file must identify exactly the same declaration."""
    return (
        hit.revision == source.revision
        and source.citation_path(PurePosixPath(hit.source_uri)) == record["path"]
        and hit.language == record["language"]
        and hit.dotted == record["symbol"]
        and hit.start_line == record["start_line"]
        and hit.end_line == record["end_line"]
    )
