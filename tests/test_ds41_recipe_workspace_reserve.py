"""A DeepSeek-V4.1 build keeps out of its KV arena what its recipes actually ask for in
workspace, and a build whose recipes need more than that is refused with both numbers named.
Hardware-free — no card, no checkpoint, no built extension.

Found on Typhon at 4 cards: the start ran 35 minutes, made its 3,981-slab arena, and died in

    compile ds41_ffn_paged_T1024: synDeviceMalloc(g_dev, size, 0, 0, &c->ws)
    failed: status=26 (Generic failure)

naming neither the size it wanted nor the room that was left. The arena and a recipe's workspace
come from one device pool, and the arena is sized from the free memory less `workspace_reserve`,
so a workspace larger than the reserve can only fail like that.

Three measurements settle the design (from `/tmp/wsx.py` and `/tmp/full4.py` on the serving host,
which build every graph with an empty weight dict, so no checkpoint is read):

- 8 ranks, 301 recipes: the largest workspace is 2,381 MiB (`index_select_T2048_user_pf576`),
  inside the 3,392 MiB the reserve's context term leaves for workspaces, with 1,011 MiB spare. So
  the 8-card arena keeps its 17,005 slabs: at that rank count the measured term loses the `max`.
- 4 ranks, the same 301 graphs: `ds41_ffn_paged_T1024` asks 3,434 MiB, 42 MiB over. Half the ranks
  double each rank's expert width, and nothing in the reserve contains the rank count, so the ask
  grew 9x while the room did not.
- 2 ranks: the same recipe asks 6,393 MiB. That count is refused before any of this, by the weight
  fit check in `deploy/serving.py` (its device-resident weights need 152 GiB per card).

Covering the ask is not the whole of it. `attach` cuts the arena from the free memory less the
reserve, and the same held-back memory then holds, in order: the step table buffer (`attach`'s
`self.table`, 41.8 MiB, the same at 4 and 8 ranks), the vision tower's buffers (`vision_bytes()`,
already a term), what the recipe LOADS malloc per recipe, and one workspace. Measured on a 200-slab
arena, so the arena is out of the way (`/tmp/preflight.py <ranks> 23.0`), the loads' own data is the
whole build's cost less the largest workspace: 4,283.8 - 3,433.9 = 849.9 MiB at 4 ranks, 3,231.1 -
2,381.2 = 849.9 MiB at 8 — a property of the recipe set, not of the rank count. With only the ask as
a term, the 4-card build built its 3,966-slab arena and died in

    load recipe ds41_ffn_paged_T1024: synDeviceMalloc(...) failed: status=26

because the loads had nothing left to malloc out of: the reserve kept 3,679 MiB and the build needed
4,326 MiB.

The room is `text_workspace_reserve`, not `workspace_reserve`: a vision build's tower mallocs its
buffers from the same held-back memory, which story 18 (`vision.py`, and
`test_vision_memory_in_the_workspace_reserve.py`) already counts and checks.

Three pieces run from their own source, because `resin._resin` needs a built extension, the way
`test_vision_memory_in_the_workspace_reserve.py` does: the reserve property (which needs a stand-in's
`kmax`, `kb`, `_recipe_workspace` and step tables), the step table size it reads that figure off, and
the two checks.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/model.py").read_text()

# the shipped preset's context (262,144 tokens), whose context term beats the 3 GiB floor
KMAX, KB, TMAX = 266_240, 36_864, 2_048
MIB = 2**20

# the two measured asks (MiB), one per card count that serves or nearly serves
ASK_8_RANKS, ASK_4_RANKS = 2_381 * MIB, 3_434 * MIB


def _numbers() -> dict:
    """The integer constants of model.py, so a check uses the real `RECIPE_DATA_RESERVE` and the
    real floor rather than copies of them that can drift. Handles a literal and a shift."""

    def value_of(node: ast.expr) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.LShift)
            and isinstance(node.left, ast.Constant)
            and isinstance(node.right, ast.Constant)
            and isinstance(node.left.value, int)
            and isinstance(node.right.value, int)
        ):
            return node.left.value << node.right.value
        return None

    out: dict = {}
    for node in ast.parse(MODEL).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and (value := value_of(node.value)) is not None:
                out[target.id] = value
    return out


# the step table buffer, measured: max(t.nbytes for t in a built model's tables.values())
TABLE = 43_796_224  # 41.8 MiB, the same at 4 and 8 ranks
WORKSPACE_RESERVE = _numbers()["WORKSPACE_RESERVE"]
DATA = _numbers()["RECIPE_DATA_RESERVE"]
ROOM = max(WORKSPACE_RESERVE, 4 * TMAX * (KMAX + KB) + (1 << 30))  # 3,392 MiB


def _source(*names: str) -> str:
    """The source of a definition named by ``names`` (a class, then its method). A missing name
    fails the assertion, so a check that outlives its code names the piece that went."""
    node: ast.AST = ast.parse(MODEL)
    for name in names:
        found = [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == name
        ]
        assert found, f"{name} is gone from model.py"
        node = found[0]
    return ast.get_source_segment(MODEL, node) or ""


def _check():
    """`_check_recipe_reserve` bound to a stand-in self."""

    def _workspace(self) -> int:  # type: ignore[no-untyped-def]
        return self.workspace

    namespace: dict = {"_workspace": property(_workspace)}
    exec(_source("_check_recipe_reserve"), namespace)
    return namespace["_check_recipe_reserve"]


def _model(
    workspaces: dict[str, int], ranks: int = 4, expert: int = 576
) -> SimpleNamespace:
    """Enough of a `DeepSeekV41Gaudi` for the check: its recipes, and the three numbers the
    refusal names."""
    return SimpleNamespace(
        r={n: SimpleNamespace(name=n, workspace=w) for n, w in workspaces.items()},
        text_workspace_reserve=ROOM,
        nranks=ranks,
        d=SimpleNamespace(expert=expert),
    )


class _StandIn:
    """Enough of a built `DeepSeekV41Gaudi` for the reserve properties: the numbers they read. The
    step table is a property of the real build, so it goes through the real property, which the
    caller exec'd from source."""

    def __init__(
        self,
        *,
        kmax: int,
        kb: int,
        ask: int,
        table: int,
        step_table_bytes,
    ) -> None:
        self.kmax, self.kb, self._recipe_workspace = kmax, kb, ask
        self.tables = {0: SimpleNamespace(nbytes=table)}
        self._step_table_bytes = step_table_bytes(self)


def _reserve(
    ask: int = 0, *, kmax: int = KMAX, kb: int = KB, table: int = TABLE
) -> int:
    """`text_workspace_reserve` run from its own source over a build whose measured recipe ask is
    ``ask`` (0: the preflight recorded nothing). ``kmax`` and ``kb`` stand for another context,
    ``table`` for the step table buffer of a build with other shapes."""
    namespace: dict = {
        "WORKSPACE_RESERVE": WORKSPACE_RESERVE,
        "TMAX": TMAX,
        "RECIPE_DATA_RESERVE": DATA,
    }
    for name in ("_step_table_bytes", "text_workspace_reserve"):
        exec(_source("DeepSeekV41Gaudi", name), namespace)
    model = _StandIn(
        kmax=kmax,
        kb=kb,
        ask=ask,
        table=table,
        step_table_bytes=namespace["_step_table_bytes"],
    )
    result = namespace["text_workspace_reserve"](model)
    assert isinstance(result, int), f"the reserve returned {result!r}"
    return result


class _Build:
    """Enough of a built `DeepSeekV41Gaudi` to run the preflight, and the preflight run against it.

    The reserve property is its own source over this build's recorded ask, so the figure the check
    logs is the figure the reserve would give. ``fails_at`` names the recipe whose compile raises,
    standing for the ``synDeviceMalloc`` status 26 that ended the 35 minute start: only the recipes
    named up to it get compiled.
    """

    def __init__(
        self,
        asks: dict[str, int],
        *,
        fails_at: str | None = None,
        rank: int = 0,
        ranks: int = 4,
    ) -> None:
        self._recipe_workspace = 0
        self.tables = {0: SimpleNamespace(nbytes=TABLE)}
        self.rank, self.nranks = rank, ranks
        self.asks, self.fails_at = asks, fails_at
        self.released_at: int | None = (
            None  # what the device saw when it freed the workspace
        )
        self.destroyed: list[str] = []  # every graph the check finished with
        self.line = ""  # what rank 0 logged ("" when the check stayed quiet)
        self.device = SimpleNamespace(
            lib=SimpleNamespace(rg_workspace_release=self._release),
            check=lambda code, note: code,
        )
        self.recipes = SimpleNamespace(compile=self._compile)
        self.error = self._run()

    @property
    def asked(self) -> int:
        """What the preflight recorded as this build's largest workspace."""
        return self._recipe_workspace

    @property
    def text_workspace_reserve(self) -> int:
        """The reserve property, run from its own source over what this build recorded."""
        return _reserve(ask=self._recipe_workspace)

    def log(self, message: str) -> None:
        self.line = message

    def _moe_and_select_graphs(self) -> dict[str, SimpleNamespace]:
        """The preflight's graphs. The real one builds them, which needs a card; the check only
        iterates what this returns and destroys each."""
        names = list(self.asks)
        if self.fails_at is not None:
            names = names[: names.index(self.fails_at) + 1]
        return {
            n: SimpleNamespace(name=n, destroy=lambda n=n: self.destroyed.append(n))
            for n in names
        }

    def _compile(self, graph: SimpleNamespace) -> SimpleNamespace:
        """What `RecipeCache.compile` answers for one graph: the recipe, and its workspace."""
        if graph.name == self.fails_at:
            raise RuntimeError(
                f"compile {graph.name}: synDeviceMalloc(g_dev, size, 0, 0, &c->ws) "
                "failed: status=26 (Generic failure)"
            )
        return SimpleNamespace(name=graph.name, workspace=self.asks[graph.name])

    def _release(self) -> int:
        """`rg_workspace_release`: free the workspace, recording the asks kept so far."""
        self.released_at = self._recipe_workspace
        return 0

    def _run(self) -> Exception | None:
        """`_check_recipe_workspace`, from its own source, against this build. What it raises is
        returned rather than let out: what the build recorded is the point of every call."""
        namespace: dict = {}
        exec(_source("DeepSeekV41Gaudi", "_check_recipe_workspace"), namespace)
        try:
            namespace["_check_recipe_workspace"](self)
        except Exception as raised:  # noqa: BLE001 - the caller reads it
            return raised
        return None


def test_the_reserve_that_leaves_room_for_a_workspace_is_the_one_without_the_tower() -> None:
    """`attach` subtracts `workspace_reserve` from the free memory, and that total includes the
    vision tower's buffers, which `attach` then mallocs. The workspace can only use what is left
    of the total once the tower has its share, so the check measures against the term before it."""
    assert "self.text_workspace_reserve" in _source("_check_recipe_reserve")
    assert "workspace_reserve" in _source("workspace_reserve")


def test_a_build_whose_recipe_outgrows_the_room_is_refused_with_both_numbers() -> None:
    """What 4 cards measured: 3,434 MiB asked against 3,392 MiB kept. A message with no numbers
    is what made that start-up take 35 minutes to say nothing."""
    over = 3_434 * MIB
    with pytest.raises(MemoryError) as raised:
        _check()(_model({"ds41_ffn_paged_T1024": over}))
    text = str(raised.value)
    assert "3,434 MiB" in text, text
    assert "3,392 MiB" in text, text
    assert "ds41_ffn_paged_T1024" in text, text  # which recipe


def test_the_refusal_says_what_would_change_the_ask() -> None:
    """The rank count is the knob: halving it doubles the expert width and so the workspace."""
    with pytest.raises(MemoryError) as raised:
        _check()(_model({"ffn": 4_500 * MIB}, ranks=4, expert=576))
    text = str(raised.value)
    assert "4 ranks" in text and "576" in text, text


def test_a_build_inside_the_room_passes() -> None:
    """8 cards serves today: its 301 recipes ask at most 2,381 MiB, inside the room, so the check
    must stay quiet. A check that refused a working layout would be worse than the failure it
    replaced. The room covers what the preflight measured, so only a family it could not compile —
    one that takes the arena's geometry — can still be over."""
    _check()(
        _model(
            {
                "ds41_index_select_T2048_K266240_user_pf576": ASK_8_RANKS,
                "ds41_ffn_paged_T1024": 381 * MIB,
                "glm_sample_T2048_R1_n8": 1_011 * MIB,
            },
            ranks=8,
            expert=288,
        )
    )


def test_the_widest_recipe_decides_not_the_first_one() -> None:
    """The reserve covers the largest workspace, since one workspace serves every recipe."""
    with pytest.raises(MemoryError) as raised:
        _check()(_model({"small": 10 * MIB, "big": 9_000 * MIB}))
    assert "big" in str(raised.value)


def test_the_reserve_keeps_what_a_4_rank_build_holds_of_it() -> None:
    """What the change exists for. The ask alone was not enough: `attach` cuts the arena from the free
    memory less the reserve, and the same held-back memory then has to hold this build's step table
    buffer, what the recipe loads malloc, and one workspace. With only the ask as a term the 4-card
    build built its arena and died in `load recipe ds41_ffn_paged_T1024: ... status=26`, with 1,678
    MiB free where the workspace needed 3,434 MiB."""
    kept = _reserve(ASK_4_RANKS)
    assert kept == ASK_4_RANKS + TABLE + DATA, (
        "the reserve must cover the ask, the step table and the loads' data"
    )
    assert kept > ROOM, "4 cards' recipe holdback must beat the context term"
    assert round(kept / MIB) == 4_326, (
        f"4 cards' arena gives up {round((kept - ROOM) / MIB)} MiB of what the context term sized"
    )


def test_the_build_holds_its_step_table_figure_in_one_place() -> None:
    """`attach` mallocs the step table buffer and the reserve has to keep room for it, so both read
    one property. Two copies of that figure drift the first time a shape adds a table, and the
    reserve stops saying what the build holds."""
    assert "max(t.nbytes for t in self.tables.values())" in _source(
        "DeepSeekV41Gaudi", "_step_table_bytes"
    ), "the term is no longer the buffer attach mallocs"
    assert "self.table = self._malloc(self._step_table_bytes)" in _source(
        "DeepSeekV41Gaudi", "attach"
    ), "attach went back to its own copy of the size"


def test_the_loads_data_allowance_cannot_grow_past_what_8_ranks_can_tolerate() -> None:
    """The allowance is flat, so the only thing that bounds it is the deployment that must not notice
    it. At 8 ranks the recipe holdback has to stay inside the 3,392 MiB context term, or that arena
    loses slabs for memory its recipes never asked for. That allows ~970 MiB; a wider constant needs
    a new measurement of both card counts, not a wider constant."""
    headroom = ROOM - ASK_8_RANKS - TABLE  # what 8 ranks' context term leaves over its own holdback
    assert DATA <= headroom, (
        f"{DATA / MIB:,.0f} MiB allowance puts 8 ranks' recipe holdback over its "
        f"{ROOM / MIB:,.0f} MiB context term ({headroom / MIB:,.0f} MiB leaves room)"
    )
    assert _reserve(ASK_8_RANKS) == ROOM, "8 ranks must keep the context term"


def test_a_build_that_recorded_nothing_keeps_the_context_term() -> None:
    """A preflight that compiled nothing leaves the reserve exactly where the context puts it, byte
    for byte, whatever the step tables and the allowance would have added. That is what keeps this
    term off every build it has not measured, including a vision build's own check, which runs
    before the preflight."""
    assert _reserve(0) == ROOM == 3_392 * MIB
    assert _reserve(0, table=10**12) == ROOM, (
        "the step table and the allowance apply to a build with no measured recipe"
    )


def test_the_8_card_reserve_keeps_its_3_392_mib() -> None:
    """The deployment that serves today. Over its 301 recipes 8 ranks ask 2,381 MiB, so the recipe
    holdback — that ask, its 41.8 MiB step table and the 850 MiB of loads' data, 3,273 MiB — stays
    under the context term, and the 8-card arena keeps all 17,005 of its slabs. A larger number here
    took cache from a build whose recipes never asked for it."""
    kept = _reserve(ASK_8_RANKS)
    assert kept == ROOM == 3_392 * MIB
    assert ASK_8_RANKS + TABLE + DATA < ROOM, (
        "8 ranks' recipe holdback must lose the max, not win it"
    )
    assert kept - ASK_8_RANKS == 1_011 * MIB, (
        "the spare memory the 8-card verdict is measured by"
    )


def test_the_reserve_is_the_floor_the_context_term_and_the_recipe_holdback() -> None:
    """All three are in the property. Dropping either of the first two would let the recipe holdback
    decide a build it says nothing about; dropping the third is the bug this change fixes."""
    body = _source("DeepSeekV41Gaudi", "text_workspace_reserve")
    assert "WORKSPACE_RESERVE" in body, "the 3 GiB floor is gone"
    assert "4 * TMAX * (self.kmax + self.kb) + (1 << 30)" in body, (
        "the context term is gone"
    )
    assert "self._recipe_workspace" in body, (
        "the measured ask is not a term of the reserve"
    )
    assert "RECIPE_DATA_RESERVE" in body, "the loads' data is not a term of the reserve"
    assert "self._step_table_bytes" in body, "the step table is not a term of the reserve"
    # a context whose term is the 3 GiB floor, so the recipe holdback decides the reserve there
    assert _reserve(ASK_8_RANKS, kmax=0, kb=0) == ASK_8_RANKS + TABLE + DATA, (
        "a context at the floor hid the recipe holdback"
    )
    assert _reserve(0, kmax=0, kb=0) == WORKSPACE_RESERVE == 3 << 30


def test_the_preflight_records_the_largest_ask_it_compiled() -> None:
    """The measurement, run: the largest ask of the compiled recipes wins, since one workspace
    serves them all, and that build's reserve then covers it."""
    for asks, wanted in (
        (
            {"ds41_ffn_paged_T1024": ASK_4_RANKS, "ds41_sel_T128": 100 * MIB},
            ASK_4_RANKS,
        ),
        (
            {"ds41_index_select_T2048": ASK_8_RANKS, "ds41_ffn_paged_T1024": 381 * MIB},
            ASK_8_RANKS,
        ),
        ({}, 0),
    ):
        build = _Build(asks)
        assert build.error is None, build.error
        assert build.asked == wanted
        assert build.destroyed == list(asks), (
            "a graph was left alive, so it holds device memory"
        )
        assert _reserve(ask=build.asked) >= wanted, (
            "the reserve does not cover what was measured"
        )


def test_the_ask_is_recorded_before_the_workspace_is_given_back() -> None:
    """The release frees the memory, so a release that ran first would lose the number the reserve
    needs: the device reports what the build had recorded at the moment of the release, and that
    must be the ask. Keeping the release matters the other way too — leaving it allocated charges
    the workspace twice, once by the reserve and once off the free memory, which on one card cost
    the arena 913 slabs."""
    build = _Build({"ds41_ffn_paged_T1024": ASK_4_RANKS})
    assert build.released_at == ASK_4_RANKS
    assert build.asked == ASK_4_RANKS


def test_the_ask_survives_a_compile_that_fails() -> None:
    """The path that raises. Compiling a later recipe can end the start in a status 26; the asks
    measured before it must still be recorded, and the workspace still given back, so a build that
    goes on to be refused states how much it wanted instead of naming nothing."""
    build = _Build(
        {"ds41_ffn_paged_T1024": ASK_4_RANKS, "ds41_sel_T2048": 9_000 * MIB},
        fails_at="ds41_sel_T2048",
    )
    assert build.error is not None and "status=26" in str(build.error), build.error
    assert build.asked == ASK_4_RANKS, (
        "the recipes compiled before the failure were dropped"
    )
    assert build.released_at == ASK_4_RANKS, "a failed preflight kept the workspace"


def test_rank_0_reports_the_ask_and_what_the_reserve_keeps() -> None:
    """The number an operator needs when a boot looks short, in the log rather than only inside a
    refusal, stated where it was measured. Rank 0 only: every rank of one build records the same
    ask, and the runner already hands the others a silent log."""
    eight = _Build({"ds41_index_select_T2048": ASK_8_RANKS}, ranks=8)
    assert "2,381 MiB" in eight.line, eight.line  # what the recipes asked
    assert "3,392 MiB" in eight.line, eight.line  # what the reserve keeps at 8 ranks
    four = _Build({"ds41_ffn_paged_T1024": ASK_4_RANKS}, ranks=4)
    assert "3,434 MiB" in four.line, four.line  # the ask, where it was measured
    assert "4,326 MiB" in four.line, (
        f"the line does not say what the reserve now keeps: {four.line}"
    )
    assert "rank 0/4" in four.line, "the line does not say whose build it measured"
    quiet = _Build({"ds41_ffn_paged_T1024": ASK_4_RANKS}, ranks=4, rank=2)
    assert quiet.line == "", "a rank other than 0 logged the same figure again"


def test_the_preflight_measures_but_does_not_refuse() -> None:
    """Its own ask is now inside the room it would have measured against, so a refusal there could
    only fire on a term it had just added. `_check_recipe_reserve` is the refusal, over every
    recipe, and still covers the arena-dependent families this one cannot compile. Both the build
    that serves and the 4-card build that measures 3,434 MiB pass here."""
    body = _source("DeepSeekV41Gaudi", "_check_recipe_workspace")
    code = body[body.index('"""', body.index('"""') + 3) + 3 :]
    assert "raise" not in code, (
        "the preflight refuses again, and cannot say anything true"
    )
    for asks, ranks in (({"ffn": ASK_4_RANKS}, 4), ({"sel": ASK_8_RANKS}, 8)):
        build = _Build(asks, ranks=ranks)
        assert build.error is None, build.error


def test_the_measured_ask_is_recorded_in_the_constructor_before_any_reader() -> None:
    """Ordering, since `text_workspace_reserve` is a property every fit path reads. The field gets
    its starting value where the other pre-flight state is, and `_check_recipe_workspace` runs
    before the weight upload — which is before `attach`, and before the two arena paths in
    `deploy/serving.py`, all of which come after a runner's model is built."""
    init = _source("DeepSeekV41Gaudi", "__init__")
    assert "self._recipe_workspace = 0" in init, (
        "no starting value: a reader could see nothing"
    )
    assert init.index("self._recipe_workspace = 0") < init.index(
        "self._check_recipe_workspace()"
    ), "the field is set after the check that fills it"
    assert init.count("self._check_recipe_workspace()") == 1
    assert init.index("self._check_recipe_workspace()") < init.index("_load("), (
        "the measurement moved after the weight upload"
    )


def test_the_vision_reserve_check_runs_before_the_measurement() -> None:
    """`_check_vision_reserve` measures an aligner region against `text_workspace_reserve`, and it
    runs before the preflight, so the measured ask is never one of its inputs. That is the honest
    ordering rather than a special case in the check: a bigger reserve could only ever give the
    tower more room, so the term cannot make a vision build that fits start refusing (story 18 owns
    that check, and `test_vision_memory_in_the_workspace_reserve.py` runs it at the recorded zero)."""
    init = _source("DeepSeekV41Gaudi", "__init__")
    assert init.index("self._check_vision_reserve()") < init.index(
        "self._check_recipe_workspace()"
    ), "the vision check now sees a measured ask it has no part in deciding"


def test_the_check_runs_after_the_recipes_exist() -> None:
    """It reads `self.r`, so a call moved before `_compile` fills it would raise on an empty dict
    rather than refuse anything. `_compile` checks as soon as the recipes are in hand."""
    body = _source("_compile")
    assert "_check_recipe_reserve" in body
    assert body.index("self.r: dict") < body.index("self._check_recipe_reserve()")
