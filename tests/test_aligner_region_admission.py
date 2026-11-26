"""Story 17 guard: a request whose images overflow one step's aligner region is refused at
admission. Hardware-free — no card, no checkpoint, no Gaudi build.

One step's aligner region holds `MAXLL` rows
(models/gaudi/resin_models_gaudi/deepseek_v41/vision.py). A request's images stack into it, and
rows past its end never reach the merge kernel: the image there answers from an earlier image's
rows and the request still returns HTTP 200. The refusal therefore belongs in front of the
runner, which is the only place that can both report it and still knows each image's grid.

Four parts, in the order a request meets them:

1. the row sum, from each image's patch grid, and the refusal itself: `align_rows` and
   `check_align_rows` in crates/resin-recipe/src/media/deepseek.rs. `cargo test -p resin-recipe`
   proves that arithmetic over the measured grids, including the sum equal to the limit;
2. the limit, which the DeepSeek recipe owns as its `align_rows` parameter, defaulting to the
   media config's `max_image_tokens` — the number the engine's `MAXLL` mirrors. That equality is
   the pin below: region and limit must not move apart alone;
3. the call site, `render_request` (crates/resin-py/src/recipe.rs), which must cover both the
   media preparation cache and a fresh `media_preprocess::process`, and only for DeepSeek;
4. the rendered request, whose rows the tests below compute from real images.

Part 4 needs the built native extension. `resin-py` does not compile on macOS (parts of it are
gated to Linux), so those tests skip there; run them on a Linux host after
`uv run python scripts/rust_build_and_types.py`.
"""

from __future__ import annotations

import ast
import io
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PilImage

from scripts.check_vision_pin import engine_geometry

try:
    from resin.recipe import Image, Message, Role, Text, get_native_recipe

except (ImportError, AttributeError):  # no built native extension on this host
    from typing import Any

    get_native_recipe: Any = None

ROOT = Path(__file__).resolve().parents[1]
VISION = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/vision.py").read_text()
MEDIA = (ROOT / "crates/resin-recipe/src/media/deepseek.rs").read_text()
RECIPE = (ROOT / "crates/resin-recipe/src/deepseek.rs").read_text()
NATIVE = (ROOT / "crates/resin-py/src/recipe.rs").read_text()
PREPROCESS = (ROOT / "crates/resin-py/src/media_preprocess.rs").read_text()

needs_native = pytest.mark.skipif(
    # The import above is the test, not the presence of the module: a stale
    # `resin/_resin.abi3.so` from an older build registers `resin._resin` in
    # `sys.modules` and then fails to expose a name this tree needs, so a
    # `"resin._resin" in sys.modules` check would run these tests on a host
    # that cannot serve them and report failures that are not the code's.
    get_native_recipe is None,
    reason="needs the built resin._resin; resin-py does not compile on macOS",
)

# The image sizes story 17 measured, and the aligner rows one image of each fills
# (goals/vision-tower/reports/aligner-region-cap.md).
GRID_TABLE = (
    (100, 100, 169),
    (560, 560, 196),
    (630, 630, 225),
    (672, 672, 256),
    (700, 700, 289),
    (840, 840, 400),
    (1280, 800, 620),
)


def python_int_constants(text: str) -> dict[str, int]:
    """The module-level integer constants of a Python module, in source order, so a name may be
    built from an earlier one (``ABUF_COLS = MAXLL + 1024``)."""

    def value_of(node: ast.expr, seen: dict[str, int]) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            return seen[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub | ast.Mult):
            left, right = value_of(node.left, seen), value_of(node.right, seen)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            return left * right
        raise TypeError(ast.dump(node))

    out: dict[str, int] = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.Assign):
            continue
        try:
            value = value_of(node.value, out)
        except (KeyError, TypeError):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                out[target.id] = value
    return out


def rust_function(text: str, name: str, *, inside: str = "") -> str:
    """The source of one Rust `fn name`, read by matching braces so a test sees the function and
    not the file around it. ``inside`` names a marker that function's body must contain, which
    picks the right one when a file defines the name twice."""
    bodies = []
    for found in re.finditer(rf"^[ \t]*(?:pub(?:\([^)]*\))? )?fn {name}\b", text, re.MULTILINE):
        depth = 0
        for position in range(text.index("{", found.end()), len(text)):
            if text[position] == "{":
                depth += 1
            elif text[position] == "}":
                depth -= 1
                if depth == 0:
                    bodies.append(text[found.start() : position + 1])
                    break
        else:
            raise AssertionError(f"{name} has no closing brace")
    if inside:
        bodies = [body for body in bodies if inside in body]
    assert bodies, f"no fn {name} containing {inside!r} survives in this file"
    assert len(bodies) == 1, f"{name} appears in {len(bodies)} matches for {inside!r}"
    return bodies[0]


def rust_statement_end(text: str, marker: str) -> int:
    """The offset just past the statement ``marker`` starts, where every bracket it opened is
    closed. A test uses it to say that code runs after a whole `if`/`else`, not in one branch."""
    depth = 0
    for position in range(text.index(marker), len(text)):
        if text[position] in "([{":
            depth += 1
        elif text[position] in ")]}":
            depth -= 1
        elif text[position] == ";" and depth == 0:
            return position + 1
    raise AssertionError(f"{marker} never ends")


def rust_default(field: str) -> int:
    """One field of the Rust media config's own `Config::default()`, read from its source."""
    block = re.search(r"impl Default for Config \{(.*?)\n\}", MEDIA, re.DOTALL)
    assert block, "the Rust media config has no 'impl Default for Config' to read"
    value = re.search(rf"{field}: ([^,\n]+),", block.group(1))
    assert value, f"the Rust media default does not set {field}"
    return int(value.group(1).strip())


def refusal_message() -> str:
    """The refusal's text, with its format placeholders left in place."""
    body = rust_function(MEDIA, "check_align_rows")
    literal = re.search(
        r'"(?:[^"\\]|\\.)*"', body[body.index("format!(") :], re.DOTALL
    )
    assert literal, "the refusal is not one message"
    return re.sub(r"\s+", " ", re.sub(r"\\\s+", " ", literal.group(0)[1:-1])).strip()


def test_the_row_limit_equals_the_engine_region_row_count() -> None:
    """`MAXLL` (the region), the checkpoint's `max_image_tokens` (pinned from its config.json),
    and the Rust media default must be one number. The recipe's limit resolves to that field, so
    a new region row count moves the limit with it. Move any one alone and this fails."""
    region_rows = python_int_constants(VISION)["MAXLL"]
    assert region_rows == engine_geometry(ROOT)["max_image_tokens"], (
        "the engine's aligner region and the Rust media config's max_image_tokens have parted"
    )
    assert region_rows == rust_default("max_image_tokens"), (
        "vision.py and the Rust media default no longer agree"
    )
    default = rust_function(RECIPE, "align_rows", inside="unwrap_or")
    assert "self.align_rows.unwrap_or(" in default, (
        "the align_rows param no longer falls back to the media config"
    )
    assert ".max_image_tokens" in default, (
        "the align_rows default is no longer the media config's max_image_tokens"
    )


def test_the_rust_table_names_the_sizes_this_file_renders() -> None:
    """The grids the Rust tests refuse and accept must be the grids this file renders, so the
    two cannot drift into different stories about the same sizes."""
    start = MEDIA.index("const GRID_TABLE")
    cells = re.findall(
        r"\((\d+),\s*(\d+),\s*(\d+),\s*\d+\)",
        MEDIA[start : start + MEDIA[start:].index("\n    ]")],
    )
    assert [(int(w), int(h), int(r)) for w, h, r in cells] == list(GRID_TABLE), cells


def test_the_refusal_message_carries_both_numbers_and_the_rule() -> None:
    """A client must fix its request from the message alone: the rows it needs, the limit that
    applies, that the limit is per step, and that it comes from `max_image_tokens` so one image
    always fits. "too many images" is the wording this story exists to replace."""
    text = refusal_message()
    assert "{rows}" in text and "{limit}" in text, text
    assert "aligner rows in one step" in text, text
    assert "(max_image_tokens)" in text, text
    assert "rewrites the region every step" in text, text
    assert "one image" in text and "stack" in text, text
    assert "too many images" not in text, text
    assert text.index("{rows}") < text.index("{limit}"), (
        "the message must give the count the client produced first, then its limit"
    )


def test_the_check_runs_on_the_prepared_media_of_both_paths() -> None:
    """`render_request` reaches prepared media two ways: the media preparation cache and a fresh
    `media_preprocess::process`. The check sits where the prepared value is in hand, so a
    conversation that resends its images is refused exactly as its first request was, and it
    runs before the prompt renders, hence before any card work (story 14: an error after
    acceptance ends the server)."""
    body = rust_function(NATIVE, "render_request")
    check = body.index("check_align_rows")
    prepared = rust_statement_end(
        body, "let preparation = if let Some(prepared) = cached"
    )
    assert prepared < check, (
        "the check no longer sees the prepared media of both paths: it runs inside one branch"
    )
    assert body.index("media_preprocess::process(") < check, (
        "the check no longer runs on the freshly prepared path"
    )
    assert check < body.index("self.recipe.render(&request)"), (
        "the check no longer runs in front of the work it refuses"
    )
    assert "self.align_row_limit" in body, "the check does not read the recipe's limit"


def test_only_the_deepseek_recipe_sets_an_aligner_row_limit() -> None:
    """The aligner region is DeepSeek's. Another recipe's media fills no region, so its row
    count stays `None` and its requests are served exactly as they are today."""
    assert NATIVE.count("align_rows = Some(") == 1, (
        "more than one recipe now sets an aligner-row limit"
    )
    arms = NATIVE[NATIVE.index("match name {") : NATIVE.index("align_rows = Some(")]
    assert '"deepseek_v41" =>' in arms, "the limit is not set from the DeepSeek arm alone"
    body = rust_function(PREPROCESS, "align_rows")
    assert "Payload::DeepSeek(prepared, _) => Some(prepared.align_rows())" in body, (
        "the DeepSeek payload no longer reports its rows"
    )
    assert body.count("=> Some(") == 1, f"more than one payload reports rows: {body}"


class Tokenizer:
    """The smallest tokenizer the native DeepSeek recipe accepts: it has no `to_str`, so the
    recipe keeps a Python fallback tokenizer and the image token gets an arbitrary id."""

    def __init__(self) -> None:
        self.tokens: dict[str, int] = {}

    def encode(self, text, *, add_special_tokens=False):
        return list(text.encode())

    def decode(self, ids, *, skip_special_tokens=False):
        return bytes(ids).decode()

    def convert_tokens_to_ids(self, text):
        return self.tokens.setdefault(text, 1000 + len(self.tokens))

    def convert_ids_to_tokens(self, token):
        return next(text for text, value in self.tokens.items() if token == value)


def recipe_with_limit(rows: int, tokenizer=None):
    """A DeepSeek recipe whose aligner region holds ``rows`` rows, with the checkpoint's own
    image geometry, so an image fills the rows the table names for its size."""
    return get_native_recipe("deepseek_v41", tokenizer or Tokenizer(), align_rows=rows)


def an_image(seed: int = 0, width: int = 64, height: int = 64):
    """An encoded PNG of a given size, so the recipe can key its preparation cache by content.
    The seed keeps a request's images distinct, the way a real request's images are."""
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[seed % height, seed % width] = 1 + seed % 250
    output = io.BytesIO()
    PilImage.fromarray(pixels).save(output, format="PNG")
    return Image.from_bytes(output.getvalue(), media_type="image/png")


def render(recipe, *images):
    blocks = [block for image in images for block in (image, Text("go"))]
    return recipe.render([Message(Role.USER, blocks)])


@needs_native
def test_the_native_recipe_takes_an_align_rows_limit() -> None:
    assert recipe_with_limit(1024) is not None
    assert get_native_recipe("deepseek_v41", Tokenizer()) is not None


@needs_native
@pytest.mark.parametrize("width,height,rows", GRID_TABLE)
def test_rows_past_the_region_are_refused_naming_both_numbers(width, height, rows) -> None:
    """One image of each measured size, rendered for real against a region one row too small:
    the refusal names the rows the request needs and the limit that applies, and it returns no
    media."""
    recipe = recipe_with_limit(rows - 1)
    with pytest.raises(
        ValueError, match=re.escape(f"need {rows} aligner rows in one step")
    ) as caught:
        render(recipe, an_image(width=width, height=height))
    assert f"holds {rows - 1} rows (max_image_tokens)" in str(caught.value), str(caught.value)


@needs_native
@pytest.mark.parametrize("width,height,rows", GRID_TABLE)
def test_rows_that_reach_the_region_exactly_are_still_served(width, height, rows) -> None:
    """The rule is "more than the region", never "as much as the region": the sum equal to the
    limit is admitted, and the same request one row larger is refused."""
    assert render(recipe_with_limit(rows), an_image(width=width, height=height)).media is not None
    with pytest.raises(ValueError):
        render(recipe_with_limit(rows - 1), an_image(width=width, height=height))


@needs_native
def test_five_images_of_672_are_refused_and_four_are_served() -> None:
    """The story's exact case at the default limit: 4 x 672 x 672 fills 1024 rows and is served;
    the fifth image needs 1280 and its content would never have arrived."""
    recipe = recipe_with_limit(1024)
    images = [an_image(seed=seed, width=672, height=672) for seed in range(5)]
    assert render(recipe, *images[:4]).media is not None
    with pytest.raises(ValueError, match="need 1280 aligner rows in one step") as caught:
        render(recipe, *images)
    assert "holds 1024 rows (max_image_tokens)" in str(caught.value), str(caught.value)
    assert "too many images" not in str(caught.value)


@needs_native
@pytest.mark.parametrize(
    "width,height",
    [(4000, 8), (8, 4000), (1920, 1080), (1280, 800), (672, 672), (544, 544)],
)
def test_one_image_of_any_shape_is_never_refused(width, height) -> None:
    """One image always fits, at the default limit, whatever its shape: geometry caps its tokens
    at `max_image_tokens` and its aligned rows are fewer than its tokens."""
    recipe = get_native_recipe("deepseek_v41", Tokenizer())
    assert render(recipe, an_image(width=width, height=height)).media is not None


@needs_native
def test_an_aspect_ratio_the_padding_cannot_fill_is_refused_before_the_row_check() -> None:
    """A 1 x 65536 image needs 511 aligner rows, so it is not the row check's case: the padding
    that fits its content into the patch grid rounds to zero pixels across, which the preprocessor
    has refused since before story 17 (crates/resin-recipe/src/media/deepseek.rs, `pad`). It is
    refused all the same, and by the check that comes first — media preparation, in front of
    admission. That ordering is what this pins, because a request cannot reach the row sum with a
    grid the tower could not hold."""
    recipe = get_native_recipe("deepseek_v41", Tokenizer())
    with pytest.raises(ValueError, match="aspect ratio is too extreme"):
        render(recipe, an_image(width=1, height=65536))


def a_native_tokenizer():
    """A byte-level tokenizer that serialises, so the recipe encodes in Rust and its image
    preparation can be keyed by content. `test_recipe.py::_byte_tokenizer` is the same shape."""
    tokenizers = pytest.importorskip(
        "tokenizers", reason="the preparation cache needs a native tokenizer"
    )
    alphabet = tokenizers.pre_tokenizers.ByteLevel.alphabet()
    backend = tokenizers.Tokenizer(
        tokenizers.models.BPE({character: index for index, character in enumerate(sorted(alphabet))}, [])
    )
    backend.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    backend.decoder = tokenizers.decoders.ByteLevel()
    backend.add_special_tokens(
        [
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<｜deepseek_image｜>",
            "<｜System｜>",
            "<｜latest_reminder｜>",
        ]
    )
    assert backend.to_str(), "a tokenizer that cannot serialise is not a native one"
    return backend


@needs_native
def test_a_repeated_request_is_refused_from_the_preparation_cache_too() -> None:
    """The cached preparation carries the same grids, so a conversation that resends its images
    is refused on every turn, not only on the first turn that did the decode work.

    The counters only move for a recipe whose preparation is keyable by content, which needs a
    native tokenizer: `media_preprocess::cache_key` returns no key for a Python one, because a
    Python object's bytes are not known to be unchanged. So this renders through a real tokenizer
    rather than the fallback the rest of the file uses (`Tokenizer`), and the counters say what
    the test is for: one decode, then two renders served from the cached preparation."""
    recipe = recipe_with_limit(844, a_native_tokenizer())
    assert recipe.tokenizer.is_native
    images = [an_image(seed=seed, width=64, height=64) for seed in range(5)]
    for _ in range(3):
        with pytest.raises(ValueError, match="need 845 aligner rows in one step"):
            render(recipe, *images)
    info = recipe._media_preparation_cache_info()
    assert info["misses"] == 1 and info["hits"] == 2, info


@needs_native
def test_a_text_only_request_is_unaffected() -> None:
    assert render(recipe_with_limit(1)).media is None
