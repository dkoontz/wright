"""The DeepSeek-V4.1 program builders must bind every step-table input their graphs declare, in the
target program and in the DSpark draft program alike. No card, no checkpoint, no Rust extension: the
check reads the two modules' source.

A recipe's persistent inputs resolve in `DeepSeekV41Gaudi._op` in this order: the names dict the
program builder passes, then the layer's weights, then all weights, then the model's buffers, then
its constants. A step table (``vit.vmeta``, the merge's span start, grid and aligner row base) is in
none of those, so it reaches a launch only by name. Story 02 was verified with ``--spec-draft-n-max
0``, so no draft program was ever built in a vision build: ``_embed_names`` is where both programs
now take the embedding's binds, and these tests fail if a vision build's table entry binds in one
program and not the other.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

DS41 = (
    Path(__file__).resolve().parents[1] / "models/gaudi/resin_models_gaudi/deepseek_v41"
)
MODEL = (DS41 / "model.py").read_text()
LAYERS = (DS41 / "layers.py").read_text()
VISION = (DS41 / "vision.py").read_text()

VIT_NAME = r'"(vit\.[\w.]+)"'


def _source(module: str, *path: str) -> str:
    """The source of ``module``, or of the function or class ``path`` (a method chain, e.g. "_Tables",
    "__init__"); empty when a name is gone, which the tests then report as a missing bind."""
    node: ast.AST = ast.parse(module)
    for name in path:
        found = [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == name
        ]
        if not found:
            return ""
        node = found[0]
    return module if not path else ast.get_source_segment(module, node) or ""


def _names(module: str, *path: str) -> set[str]:
    return set(re.findall(VIT_NAME, _source(module, *path)))


# the vit.* inputs of the language model's graphs, by how _op resolves each one
GRAPH_INPUTS = set(re.findall(r'input\(\s*"(vit\.[\w.]+)"\s*[,)]', LAYERS))
WEIGHTS = {
    f"vit.{k}"
    for k in re.findall(
        r'^\s*out\["([\w.]+)"\] =', _source(VISION, "prepare_vision"), re.M
    )
}
TOWER_BUFFERS = _names(
    VISION
)  # VisionTower registers its region and its grids as model buffers
TABLES = _names(MODEL, "_embed_names")


def test_every_vision_graph_input_resolves() -> None:
    """A graph's ``vit.*`` input is a weight, a tower buffer the model holds, or a step table named in
    the shared embed builder; anything else raises ``unbound`` at the first build of a vision step."""
    assert GRAPH_INPUTS, "the graphs declare no vision inputs: this check found nothing"
    assert GRAPH_INPUTS <= WEIGHTS | TOWER_BUFFERS | TABLES


def test_a_step_table_input_is_bound_in_the_shared_builder() -> None:
    """The tables are the inputs a program builder must name; both programs call ``_embed_names``, and
    neither names a table entry itself, so the target and draft embed ops cannot diverge again."""
    tables = GRAPH_INPUTS - WEIGHTS - TOWER_BUFFERS
    assert _source(MODEL, "_embed_names"), "the programs have no shared embed builder"
    assert tables == TABLES
    for builder in ("_program", "_draft_program"):
        body = _source(MODEL, builder)
        assert "_embed_names(s, head)" in body, f"{builder} builds its embed op alone"
        assert not re.findall(VIT_NAME, body), (
            f"{builder} binds a vision table on its own"
        )


def test_embed_names_binds_tables_the_step_tables_class_has() -> None:
    """Each table the embed builder names is one ``_Tables`` lays out for a shape."""
    added = set(
        re.findall(r'add\(\s*"([\w.]+)"', _source(MODEL, "_Tables", "__init__"))
    )
    assert TABLES <= added


GRAPHS = {  # layers.py's graph builders, by name
    n.name: ast.get_source_segment(LAYERS, n) or ""
    for n in ast.parse(LAYERS).body
    if isinstance(n, ast.FunctionDef)
}
RECIPES = dict(  # the recipe keys of ``_graphs``, by the builder that makes them
    re.findall(r'graphs\["(\w+)"[^\]]*\]\s*=\s*L\.(\w+)\(', _source(MODEL, "_graphs"))
)


def _op_call(body: str, key: str) -> str:
    """The text of the ``_op`` call for recipe ``key`` (empty when the builder makes no such op)"""
    at = body.find(f'self.r["{key}"')
    if at < 0 or body.rfind("_op(", 0, at) < 0:
        return ""
    start, depth = body.index("(", body.rfind("_op(", 0, at)), 0
    for i in range(start, len(body)):
        depth += body[i] == "("
        depth -= body[i] == ")"
        if depth == 0:
            return body[start:i]
    return ""


def test_the_image_router_gets_the_token_table() -> None:
    """``ffn_graph`` picks ``router_bias_vl`` for a column whose token is the image marker, so it reads the
    ``tok`` table too: every program that runs it, the draft program included, must name ``tok`` for it."""
    routers = {
        fn
        for fn, body in GRAPHS.items()
        if 'input("router_bias_vl"' in body and 'input("tok"' in body
    }
    assert routers == {"ffn_graph"}, (
        "the vision router moved: this check needs updating"
    )
    for builder in ("_program", "_draft_program"):
        prog = _source(MODEL, builder)
        for key, fn in RECIPES.items():
            call = _op_call(prog, key)
            if fn in routers and call:
                named = '"tok"' in call or "**head" in call
                assert named, (
                    f"{builder}: {key} routes image tokens with no token table"
                )
