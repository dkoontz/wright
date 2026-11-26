"""Story 04 guard: several images in one request stay distinct. Hardware-free — no card, no
checkpoint, no Rust extension. It checks the geometry that decides where a request's aligner rows
go, the media-table groups a step gets, and the three sites the story needs.

The three sites (goals/vision-tower/reports/story-validation-map.md, story 04 section):

1. the tower graph must not bind the align region at all (Synapse plans its graph tensors onto the
   bound addresses, and the plan tramples the region's front; story 04 round 5): it ends at the
   aligner GEMM writing ``vit.abuf``, and ``VisionTower.forward`` copies each image's rows into the
   region at its own row, with ``d2d``, after the launch;
2. the step's media table (``vit.vmeta``) must list every image whose span reaches the step. The
   Rust fill does that (`media_table` in crates/resin-gaudi/src/ds41/mod.rs); its own unit tests run
   under ``cargo test -p resin-gaudi``, and the Python model of it lives in ``vision.vmeta_groups``;
3. the merge kernel must scan that list and stop at the fill's end marker.

``resin._resin`` is not importable on a machine without a built extension, so the one executed
piece — the media-table geometry — is loaded by running the function's own source, the same trick
tests/test_ds41_draft_binds.py uses to stay card-free."""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS41 = ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41"
KERNELS = ROOT / "models/gaudi/resin_models_gaudi/kernels"
VISION = (DS41 / "vision.py").read_text()
LAYERS = (DS41 / "layers.py").read_text()
MODEL = (DS41 / "model.py").read_text()
RUNNER = (DS41 / "runner.py").read_text()
EXECUTOR = (ROOT / "crates/resin-py/src/gaudi_ds41.rs").read_text()
RUST = (ROOT / "crates/resin-gaudi/src/ds41/mod.rs").read_text()
COPY = (KERNELS / "vit_copy.c").read_text()
MERGE = (KERNELS / "vit_merge.c").read_text()
GLUE = (ROOT / "models/gaudi/resin_models_gaudi/synapse/native/glue.cpp").read_text()


def _source(module: str, *path: str) -> str:
    """The source of ``module``, or of the function or class ``path``; empty when a name is gone,
    which the tests then report as a missing piece."""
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


def _func_body(text: str, name: str) -> str:
    """The body of the C function ``name`` in ``text`` (brace-matched), empty when it is gone."""
    match = re.search(rf"\b{name}\b\s*\([^)]*\)\s*\{{", text)
    if not match:
        return ""
    depth = 0
    for i in range(match.end() - 1, len(text)):
        depth += text[i] == "{" 
        depth -= text[i] == "}" 
        if depth == 0:
            return text[match.end() : i]
    return ""


def _module_constants(text: str, names: tuple[str, ...]) -> dict[str, int]:
    """The integer values of a module's assignments, in source order, so a name may be built from an
    earlier one (``VMETA_WORDS = 4 * (VMETA_IMAGES + 1)``)."""
    out: dict[str, int] = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.Assign):
            continue
        value = _int_value(node.value, out)
        if value is None:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                out[target.id] = value  # every name, so a later one can be built from it
    return {k: v for k, v in out.items() if k in names}


def _int_value(node: ast.expr, names: dict[str, int]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp):
        left, right = _int_value(node.left, names), _int_value(node.right, names)
        if left is None or right is None:
            return None
        for test, make in (
            (ast.Mult, lambda a, b: a * b),
            (ast.Add, lambda a, b: a + b),
            (ast.Sub, lambda a, b: a - b),
            (ast.Pow, lambda a, b: a**b),
        ):
            if isinstance(node.op, test):
                return make(left, right)
    return None


def _rust_const(name: str) -> int:
    """The value of a Rust ``pub const NAME: usize = <expr>;``, where the expression may name an
    earlier constant (``VMETA_WORDS = 4 * (VMETA_MAX + 1)``)."""
    found = re.search(rf"pub const {name}: usize = ([^;]+);", RUST)
    assert found, f"the Rust engine no longer defines {name}"
    names = {
        m.group(1): int(m.group(2))
        for m in re.finditer(r"pub const (\w+): usize = (\d+);", RUST)
    }
    # `usize::MAX` is how a constant says "no value" (story 19's `MEDIA_ROW_NONE`)
    expression = found.group(1).replace("usize::MAX", str(2**64 - 1))
    value = eval(expression, {"__builtins__": {}}, names)  # noqa: S307
    assert isinstance(value, int)
    return value


def _c_const(name: str, text: str) -> int:
    found = re.search(rf"#define {name} (\d+)", text)
    assert found, f"the kernel no longer defines {name}"
    return int(found.group(1))


def _table_words(name: str) -> int:
    """The word count of the step table ``name`` as ``_Tables`` lays it out."""
    body = _source(MODEL, "_Tables", "__init__")
    found = re.search(rf'add\(\s*"{re.escape(name)}"\s*,\s*\w+\s*,\s*([^)]*)\)', body)
    assert found, f"the step tables no longer reserve {name}"
    words = 1
    for part in found.group(1).split(","):
        part = part.strip()
        words *= int(part) if part.isdigit() else VMETA_WORDS
    return words


def _rust_fn(text: str, name: str) -> str:
    """The body of the Rust ``fn name`` up to the next ``fn`` (Rust source is not Python, so no ast)."""
    found = re.search(rf"fn {name}\(", text)
    assert found, f"the Rust engine no longer has fn {name}"
    rest = text[found.end() :]
    nxt = re.search(r"\n\s*(?:pub )?fn ", rest)
    return rest[: nxt.start()] if nxt else rest


def _py_const(name: str) -> int:
    """The value of a module-level integer constant of ``vision.py``, or -1 when it is gone: a
    missing one makes the checks that need it fail with a name, not a collection error."""
    return _module_constants(VISION, (name,)).get(name, -1)


MAXLL = _module_constants(VISION, ("MAXLL",)).get("MAXLL", -1)
VMETA_IMAGES, VMETA_WORDS = _py_const("VMETA_IMAGES"), _py_const("VMETA_WORDS")
MEDIA_ROW_NONE = _py_const("MEDIA_ROW_NONE")

def _vmeta_groups():
    """``vision.vmeta_groups``, run from its own source: the function needs no imports."""
    body = _source(VISION, "vmeta_groups")
    assert body, "vision.vmeta_groups is gone"
    ns: dict[str, object] = {"VMETA_IMAGES": VMETA_IMAGES}
    exec(body, ns)  # noqa: S102
    return ns["vmeta_groups"]


def test_the_media_table_size_agrees_across_python_rust_and_the_kernel() -> None:
    """The merge kernel, the step-table layout, and the Rust fill must agree on the table's room: a
    kernel scans a fixed count, the fill writes up to it, and the table is that many groups plus the
    marker group."""
    assert VMETA_IMAGES > 0 and VMETA_WORDS > 0, "vision.py lost its table constants"
    assert _rust_const("VMETA_MAX") == _c_const("VMETA_MAX", MERGE) == VMETA_IMAGES
    assert _rust_const("VMETA_WORDS") == VMETA_WORDS == _table_words("vit.vmeta")
    assert VMETA_WORDS == 4 * (VMETA_IMAGES + 1)
    # the embed graph reads the whole table, so a kernel scan cannot pass its end
    assert re.search(r'lg\.input\("vit\.vmeta", \(VMETA_WORDS,\)', LAYERS), (
        "the embed graph no longer reads the whole media table"
    )
    assert "VMETA_WORDS" in _source(LAYERS, "embed_graph")


def test_the_tower_graph_never_binds_the_align_region() -> None:
    """Story 04's second writer was Synapse's own placement: it plans graph tensors onto the
    addresses a recipe binds, so a tower graph that binds ``vit.align`` tramples the earlier images'
    region rows on every launch (reports/story04-card-verify4.md). The region therefore stays out of
    the tower's recipe entirely: the graph ends at the a2 GEMM writing ``vit.abuf``, and
    ``VisionTower.forward`` performs the region copy itself, after the launch.
    """
    build = _source(VISION, "build_graph")
    assert 'g.input("vit.align"' not in build, (
        "the tower graph binds the align region again: Synapse will plan its tensors onto it"
    )
    assert "rg_vit_copy_f32" not in build, "the copy node is back inside the trampled graph"
    assert "vit.vbase" not in build, "the graph reads the region-row tensor no node needs anymore"
    fwd = _source(VISION, "VisionTower", "forward")
    assert "self.programs[(n_h, n_w)].launch()" in fwd, "forward no longer launches the tower"
    # story 07 added an earlier d2d (the align cache's hit path), so look past the launch
    launch = fwd.index("launch()")
    sync = fwd.index("d.d2d(", launch)
    assert sync > launch, "the region copy runs before the launch that fills the staging buffer"
    assert re.search(r"d\.d2d\(\s*self\.align \+ base \* LLM \* 4,\s*self\.abuf,\s*rows \* LLM \* 4\s*\)", fwd), (
        "the copy no longer moves abuf's rows into the region at the image's base"
    )
    assert "MAXLL - base" in fwd, "the copy no longer clamps to the region's end"
    assert "vit.vbase" not in _source(VISION, "VisionTower", "__init__"), (
        "the region-row tensor is still allocated although no node reads it"
    )


def test_the_final_aligner_gemm_writes_a_persistent_staging_buffer() -> None:
    """The aligner's last GEMM must write the persistent ``vit.abuf``, and the program must end
    there. A graph-tensor output at that address is placed by Synapse onto the bound align region
    (the story 04 second writer), and the buffer needs headroom columns because Synapse reports a
    padded maxSizes for a GEMM output and the stores reach past the declared columns.
    """
    build = _source(VISION, "build_graph")
    assert 'a2 = g.input("vit.abuf"' in build, (
        "the final aligner GEMM writes a graph tensor again: it aliases the align region"
    )
    assert re.search(r'g\.node\("gemm", \[a1, weight\("al\.w2"[^\]]*\], \[a2\], GEMM_NT\)', build), (
        "the final aligner GEMM no longer writes the staging buffer"
    )
    assert "vit.abuf" in _source(VISION, "VisionTower", "__init__"), (
        "the staging buffer is not a model buffer that _op can bind"
    )
    assert "self.abuf = model._malloc(ABUF_BYTES)" in _source(VISION, "VisionTower", "__init__"), (
        "the staging buffer lost its allocation"
    )
    assert _py_const("ABUF_COLS") == _py_const("MAXLL") + 1024, (
        "the staging buffer lost the headroom for the GEMM's padded stores"
    )
    assert re.search(r"ABUF_BYTES = \w+ \* ABUF_COLS \* 4", VISION), (
        "the staging buffer's byte count is no longer the LLM width times ABUF_COLS f32 rows"
    )


def test_forward_uploads_the_inputs_before_each_launch() -> None:
    """The per-image values are uploads, so they must land before the launch they belong to."""
    body = _source(VISION, "VisionTower", "forward")
    assert body, "VisionTower.forward is gone"
    assert re.search(r"d\.h2d\(self\.patches, pbuf\)", body), "forward no longer uploads patches"
    assert body.index("d.h2d(self.patches") < body.index("launch()"), (
        "the input upload moved after the launch"
    )


def test_one_run_launches_every_image_of_a_plan() -> None:
    """``run`` is the per-request entry: one launch per image, each at its own region row, before the
    fill is told where the spans are."""
    body = _source(VISION, "VisionTower", "run")
    assert "self.meta(media)" in body, "run does not reuse meta's region rows"
    assert "self.forward(image, base)" in body
    assert "strict=True" in body, "an image could launch with the wrong region row"
    plan = _source(RUNNER, "_forward_vision")
    assert plan, "the runner's vision step is gone"
    assert "vision.run(plan.media)" in plan, "the runner does not run every image"
    assert "vision.forward(image)" not in plan, "the runner still runs images at region row 0"


def test_media_rows_stack_the_images_of_a_request() -> None:
    """``meta`` numbers the images in prompt order and stacks their rows, so a later image's rows
    cannot land on an earlier image's (the story 04 bug: every image at row 0)."""
    body = _source(VISION, "VisionTower", "meta")
    assert "base += h * w" in body, "meta no longer stacks the images"
    assert body.count("out.append((image.start, h, w, base, row))") == 1
    assert "for row, item in enumerate(media)" in body, (
        "meta no longer names the plan row an image came from (story 19)"
    )
    run = _source(VISION, "VisionTower", "run")
    assert "meta_images" in run or "media_images" in run, (
        "run no longer walks the plan's images in meta's order"
    )


def test_a_meta_row_carries_the_plan_row_its_image_came_from() -> None:
    """Story 19: ``meta`` rows end with the plan row an image came from, which is the item of
    ``plan.media`` that held it. Two requests of one step start at the same prompt position, so this
    is the only thing that says which row's fill may list an image."""
    body = _source(VISION, "VisionTower", "meta")
    assert "enumerate(media)" in body, "meta dropped the plan row"
    # the last word of a row is the plan row, in the same order as the region rows
    assert re.search(r"out\.append\(\(image\.start, h, w, base, row\)\)", body), (
        "a meta row no longer ends with its plan row"
    )


def test_a_step_lists_every_image_whose_span_reaches_it() -> None:
    """The media table of a step, computed: live groups in prompt order, each with its span start as
    a step column, then the (0, -1, 0, 0) marker the merge's scan stops at. The whole span decides a
    hit, so a chunk that starts mid-span takes a negative start and still merges."""
    groups = _vmeta_groups()
    # a 2 x 3 grid at positions 2..10 (region row 0) and a 4 x 5 grid at 10..30 (region row 6), both
    # of the one plan row a fill of this step is handed (a lone fill is the step's row 0)
    meta = [(2, 2, 3, 0, 0), (10, 4, 5, 6, 0)]
    assert groups(meta, [(0, 8, 4)]) == [(-6, 2, 3, 0), (2, 4, 5, 6), (0, -1, 0, 0)]
    assert groups(meta, [(0, 0, 4)]) == [(2, 2, 3, 0), (0, -1, 0, 0)]
    assert groups(meta, [(0, 100, 1)]) == [(0, -1, 0, 0)]
    assert groups([], [(0, 0, 1)]) == [(0, -1, 0, 0)]
    # more images than the table holds: the list is capped, as the Rust fill caps it
    many = [(0, 1, 1, i, 0) for i in range(VMETA_IMAGES + 3)]
    assert len(groups(many, [(0, 0, 1)])) == VMETA_IMAGES + 1


def test_a_rows_fill_lists_only_that_rows_image() -> None:
    """Story 19: a prefill step fills its rows one at a time, and two requests of the same prompt
    length start at the same position, so their columns overlap. The plan row is what keeps them
    apart: a fill of row 0 lists row 0's image and a fill of row 1 lists row 1's. Before this, both
    fills listed both images, and the merge took the first span holding a column (vit_merge.c), so
    every row of the step merged the first row's image
    (reports/step-batch-image-cross-talk.md)."""
    groups = _vmeta_groups()
    # row 0's image at prompt position 1, row 1's at position 5, both 2 x 3, both rows starting at
    # position 0 — which is what two requests of the same prompt length do. `prefill_row` pushes
    # each chunk's step column as 0, so the row a fill is handed is `media_row(own, r)`.
    meta = [(1, 2, 3, 0, 0), (5, 2, 3, 6, 1)]
    fill = [(0, 0, 8)]  # the chunk a prefill row's fill is given: column 0, from position 0

    def bound(r: int) -> list[tuple[int, int, int, int, int]]:
        return [
            (s, h, w, b, 0 if own == r else MEDIA_ROW_NONE) for s, h, w, b, own in meta
        ]

    assert groups(bound(0), fill) == [(1, 2, 3, 0), (0, -1, 0, 0)]
    assert groups(bound(1), fill) == [(5, 2, 3, 6), (0, -1, 0, 0)], (
        "filling row 1 lists row 1's image alone: row 0's span holds this row's columns too, and a "
        "span listed at a column owns it (vit_merge.c)"
    )


def test_the_media_row_of_no_row_is_the_same_on_both_sides() -> None:
    """Story 19: the Rust fill and this Python model of it must agree on the row an image the fill
    may not list carries. Both are all-ones, and both compare unequal to any step column (0 for a
    chunk), which is what makes the listing row-scoped."""
    assert _rust_const("MEDIA_ROW_NONE") == MEDIA_ROW_NONE == 2**64 - 1
    assert MEDIA_ROW_NONE != 0, "the row of no row must not read as row 0"
    # the row an image is listed at is the step column of the row being filled, never this value
    table = _rust_fn(RUST, "media_table")
    assert "if own as u64 != column as u64" in table, (
        "the fill's media table stopped comparing an image's row with the row being filled"
    )
    groups = _vmeta_groups()
    assert "if own != column:" in _source(VISION, "vmeta_groups")
    assert groups([(1, 1, 1, 0, MEDIA_ROW_NONE)], [(0, 0, 8)]) == [(0, -1, 0, 0)], (
        "an image of another row is listed on this row's fill"
    )


def test_the_merge_scans_the_table_and_stops_at_the_marker() -> None:
    """The kernel takes the first group whose span holds the column (the payload's checks keep spans
    ordered and disjoint), and stops at the marker so a text step reads one word (story 10)."""
    assert "for (int g = 0; g < VMETA_MAX; g++)" in MERGE
    assert "if (h <= 0)" in MERGE, "the scan lost the end marker"
    assert "meta_i32(vmeta, 4 * g + 1)" in MERGE, "the scan reads the marker's height"
    assert "spans do not overlap" in MERGE, "the scan no longer stops at the owning image"


def test_the_rust_fill_writes_the_marker_the_kernel_reads() -> None:
    """Both ends of site 2: the fill lists every reaching image, then the marker group."""
    table = _rust_fn(RUST, "media_table")
    assert table, "the fill's media table moved out of media_table"
    assert "[0i64, -1, 0, 0]" in table, "the fill's marker group changed"
    assert "live.truncate(VMETA_MAX)" in table, "the fill no longer caps a huge request"
    assert "media_table(model, tables, &mut w, rows)" in RUST, "the fill stopped writing the table"


def test_the_runner_no_longer_refuses_a_multi_image_plan() -> None:
    """The dead ``images > 1`` refusal counted plan slots (one per row), not images, and a refusal
    raised from ``forward`` ends the actor and the server (story 14). Story 04 needs it gone."""
    check = _rust_fn(EXECUTOR, "check_plan")
    assert check, "check_plan is gone: this guard needs updating"
    assert "one image per request" not in check
    assert "no vision tower" in check, "a text-only build stopped refusing image plans"


def test_an_overflowing_request_is_clamped_not_fatal() -> None:
    """A request whose images need more region rows than ``MAXLL`` cannot be served from the region.
    Nothing may raise there (story 14): the snapshot clamps to the region's bytes, and forward skips
    an image with no room."""
    snap = _source(VISION, "VisionTower", "snapshot")
    assert re.search(r"min\(\s*max\(\(base \+ h \* w.*?\), default=0\),\s*MAXLL\s*\)", snap, re.S), (
        "snapshot stopped clamping to the region"
    )
    fwd = _source(VISION, "VisionTower", "forward")
    assert "if base < 0 or base >= MAXLL:" in fwd
    skipped = fwd.split("if base < 0 or base >= MAXLL:")[1]
    assert re.match(r"(?:\s*#[^\n]*\n)+\s*return\b", skipped), (
        "an image with no room is not skipped"
    )
