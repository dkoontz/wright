"""DeepSeek-V4.1-Flash on Gaudi2 as a Resin managed runner: one tensor-parallel rank per process.

The Engine owns the paged cache: every plan names each row's WINDOW blocks (the 128-token pages a query can still
see) and HISTORY blocks (compressed entries). Every rank receives the same plan, runs the same launches and
collectives, and samples the same tokens from the all-gathered logits on its own device.

Python loads the model and builds its programs at startup. Every step then runs in the native executor
(``resin._resin.Ds41Executor``, ``deepseek_v41.native``): the Engine calls its forward, enqueue and release. Prefill
rows run one at a time in chunks of up to TMAX (2048) tokens; decode rows run as one batch of up to MAX_T; with
DSpark, a decode step of up to DSPARK_ROWS rows drafts and verifies. Engram hashes each position with the three
tokens before it: the executor's Engram context (``Ds41Context``) keeps each sequence's newest tokens, by position,
and the last three tokens of each WINDOW block, for a sequence that the Engine's prefix cache starts from cached
blocks.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from resin import BatchPhase, ForwardOutput, RunnerConfig, RunnerMetrics
from resin.backend.resources import CachePoolBinding
from resin.backend.speculative import SpeculativeStats
from resin.backend.topology import ParallelismCapabilities
from resin.models.deepseek_v41 import DeepSeekV41Config
from resin_models_gaudi import ranks
from resin_models_gaudi.deepseek_v41.cache import (
    CacheGeometry,
)
from resin_models_gaudi.deepseek_v41.model import (
    DSPARK_ROWS,
    MAX_T,
    TMAX,
    DeepSeekV41Gaudi,
)
from resin_models_gaudi.deepseek_v41.native import build_executor
from resin_models_gaudi.deepseek_v41.vision import MAXLL, region_rows
from resin_models_gaudi.loading.progress import info

PREFILL_CHUNK_SIZE = TMAX
MAX_BATCH = 64
# decode continuations cross cache blocks; a chain ends every this many tokens of a row so that the prefix cache
# can publish (it publishes between chains)
CONTINUATION_PUBLISH_TOKENS = 2048
# bounded replay's kept span: a prefill runs the layers after the cut only on a prompt's last this many positions
REPLAY_TOKENS = 256



class DeepSeekV41GaudiRunner:
    """``ManagedRunner`` over ``DeepSeekV41Gaudi``; tensor parallel over ``groups``' attention replica."""

    parallelism_capabilities = ParallelismCapabilities(attn_tp=True, expert_tp=True)

    def __init__(
        self,
        checkpoint: str,
        *,
        groups=None,
        card: int | None = None,
        max_batch_size: int = MAX_T,
        max_seq_len: int = 16384,
        parent_capacity: int | None = None,
        num_layers: int | None = None,
        engram: str = "card",
        draft_tokens: int = 0,
        replay: int | None = None,
        defer_cache: bool = False,
        native_ranks=None,
        log=info,
    ) -> None:
        """``replay``: bounded replay's kept span (prompt positions whose layers after the cut run; 0: off;
        None: ``RESIN_DS41_REPLAY``, default REPLAY_TOKENS). See ``DeepSeekV41Gaudi.launch_replay``.

        ``defer_cache``: load the weights and stop; :meth:`attach` then makes the cache arena and what
        depends on its capacity. Every rank attaches at the same time (the capacity is agreed over the ranks).

        ``native_ranks``: this process's ``resin._resin.GaudiRanks``, a tensor-parallel replica without Gloo (in
        place of ``groups``): the group makes the HCCL communicator and agrees the cache capacity, and after the
        start rank 0's native executor sends each runner call to the other ranks, which ``serve``."""
        if replay is None:
            replay = int(os.environ.get("RESIN_DS41_REPLAY", REPLAY_TOKENS))
        self.replay = replay
        if max_batch_size > MAX_BATCH:
            raise ValueError(f"max_batch_size exceeds {MAX_BATCH}")
        self.groups = groups
        self.native_ranks = native_ranks
        if native_ranks is not None:
            if groups is not None:
                raise ValueError("native ranks take no parallel groups")
            from resin_models_gaudi.synapse.runtime import open_device

            self.device = open_device(card)
            if native_ranks.size > 1:
                native_ranks.ccl_init(self.device.glue)
            rank, nranks = native_ranks.rank, native_ranks.size
        else:
            self.device, rank, nranks = ranks.open_rank(groups, card, "DeepSeek-V4.1-Flash")
        self.rank, self.nranks = rank, nranks
        cfg = DeepSeekV41Config.from_hugging_face(
            json.loads((Path(checkpoint) / "config.json").read_text())
        )
        self.config = cfg
        self.max_batch_size, self.max_seq_len = max_batch_size, max_seq_len
        # DSpark: decode steps of up to DSPARK_ROWS rows verify each row's anchor and draft_tokens drafts
        if draft_tokens and not 0 < draft_tokens <= cfg.dspark_block_size:
            raise ValueError(
                f"draft_tokens: 1 to {cfg.dspark_block_size} (the DSpark block)"
            )
        speculative = draft_tokens > 0
        self.speculative_tokens = draft_tokens
        self.speculate = (
            speculative  # (off: plain decoding with the same graphs, for parity)
        )
        self.lookahead = (
            draft_tokens  # a verify step writes positions p .. p + draft_tokens
        )
        self._speculation = SpeculativeStats(draft_tokens)
        geometry = CacheGeometry.from_config(
            cfg,
            layers=num_layers,
            max_write=TMAX,
            draft_layers=cfg.num_nextn_predict_layers if speculative else 0,
        )

        if draft_tokens + 1 > geometry.max_pending_columns:
            raise ValueError(
                f"draft_tokens: a verify step writes at most {geometry.max_pending_columns} positions of a row "
                "(its pending-state slots)"
            )

        self._parent_capacity = parent_capacity

        barrier = None
        if native_ranks is not None and nranks > 1:
            barrier = native_ranks.barrier
        elif groups is not None and nranks > 1:
            barrier = lambda: ranks.barrier(groups.replica.handle)  # noqa: E731
        self._barrier = barrier
        self.geometry = geometry
        self.model = DeepSeekV41Gaudi(
            self.device, checkpoint, cfg, capacity=self._fit, max_seq_len=max_seq_len, rank=rank, nranks=nranks,
            layers=num_layers, engram=engram, barrier=barrier, log=log if rank == 0 else (lambda *_: None),
            dspark=speculative, replay=replay, defer_cache=True,
        )  # fmt: skip
        if barrier is not None:
            barrier()
        self.vocab_size = cfg.vocab_size
        self.executor = None  # the native executor, made at attach
        if not defer_cache:
            self.attach()

    @property
    def own_slab_rows(self) -> int:
        """This model's slab, for planning an arena that other models share."""
        return self.geometry.own_slab_rows

    @property
    def slab_unit(self) -> int:
        """A shared slab is a multiple of this many rows (whole 1024-row arena blocks)."""
        return 1024

    @property
    def workspace_reserve(self) -> int:
        return self.model.workspace_reserve

    def shared_capacity(self, free: int, slab_rows: int) -> int:
        """The slabs of ``slab_rows`` rows, with this model's pending state for each, that ``free`` bytes
        hold (for an arena that other models share), less ``parent_capacity`` when that is smaller."""
        return ranks.requested_capacity(
            self.geometry.with_slab_rows(slab_rows).capacity_for(free), self._parent_capacity
        )

    def _fit(self, free: int) -> int:
        """the arena every rank can hold: the smallest free memory over the ranks"""
        if self.native_ranks is not None:
            free = self.native_ranks.min(free)
        else:
            free = ranks.min_over_ranks(free, self.groups)
        return ranks.requested_capacity(
            self.geometry.capacity_for(free), self._parent_capacity
        )

    def attach(
        self,
        capacity: int | None = None,
        *,
        slab_rows: int | None = None,
        arena: int | None = None,
    ) -> None:
        """Make the cache arena: ``capacity`` slabs, or the most that every rank's free memory holds (less
        ``parent_capacity`` when that is smaller); then the recipes, the cache layout and the runner config.
        ``slab_rows``: slabs of that many rows, which another model's slabs share. ``arena``: the address of
        a shared arena of ``capacity`` slabs (see ``DeepSeekV41Gaudi.attach``)."""
        if slab_rows is not None:
            self.geometry = self.geometry.with_slab_rows(slab_rows)
        cfg, geometry, replay = self.config, self.geometry, self.replay
        self.model.attach(
            self._fit if capacity is None else capacity, slab_rows=slab_rows, arena=arena
        )
        if self._barrier is not None:
            self._barrier()
        self.cache_layout = geometry.layout(self.model.capacity, replay)
        self._binding = CachePoolBinding(
            self.cache_layout, resource="DeepSeek-V4.1-Flash Gaudi cache"
        )
        self.runner_config = RunnerConfig(
            max_batch_tokens=PREFILL_CHUNK_SIZE,
            prefill_chunk_size=PREFILL_CHUNK_SIZE,
            continuation_prefill=True,
            cache_write_lookahead_tokens=self.lookahead,
            draft_tokens=self.speculative_tokens,
            cache_layout=self.cache_layout,
            # wider decode steps write one token a row and lease no lookahead (_decode_lookahead), so the Engine
            # keeps their continuations until a block's last token
            max_speculative_rows=DSPARK_ROWS if self.speculative_tokens else None,
            continuation_extension=CONTINUATION_PUBLISH_TOKENS,
        )
        from resin._resin import Ds41Context

        self._context = Ds41Context(
            cfg.engram_max_ngram_size - 1, geometry.window_blocks(self.model.capacity)
        )
        # the native executor (deepseek_v41.native) runs every step: the Engine calls its forward, enqueue and
        # release
        self.executor = build_executor(self)
        # Story 18: both attributes run `_check_region` before anything of the step. The Engine calls one
        # of them per step (`forward` at lib.rs:1485, `enqueue` at :1456 and for a continuation at
        # :1367-1371), and `deploy/serving.py:1845` turns overlap on for a vision model as soon as the
        # runner has an `enqueue`. Binding `enqueue` to the executor's own left that path outside the
        # check; no step it takes overflows the region today, and the check keeps it from doing so
        # silently if the enqueue rules change. See `_check_region`.
        self.forward = (
            self._forward_vision if self.model.cfg.vision else self.executor.forward
        )
        self.enqueue = (
            self._enqueue_vision if self.model.cfg.vision else self.executor.enqueue
        )
        self.release = self.executor.release
        # the executor's own counters, read with no Python beyond this wrapper (story 11 adds the
        # vision counters, which only the Python step program can see)
        self._executor_metrics = self.executor.metrics_snapshot
        self._speculation = _NativeStats(self.executor, self._speculation)
        if self.native_ranks is not None:
            self.executor.attach_ranks(self.native_ranks)
        self.compiles_at_start = self._compiles_seen = self.device.compile_count

    @property
    def kv_pool_bytes(self) -> int:
        return self.model.arena_blocks * 1024 * 512

    @property
    def drafting(self) -> bool:
        """Whether a decode step of up to DSPARK_ROWS rows drafts and verifies (DSpark loaded and switched on)."""
        return self.executor is not None and self.executor.drafting

    @drafting.setter
    def drafting(self, on: bool) -> None:
        """Switch DSpark at run time, between steps. Off: every decode step decodes one token a row with the same
        programs and leases no write lookahead; plain steps keep the drafter's inputs current, so drafts are good
        again when it goes back on. The Engine's ``max_speculative_rows`` must change with it: 0 while off,
        ``runner_config.max_speculative_rows`` while on (``runner_config`` keeps the values for drafting on).
        ``resin.bench.set_drafting`` does both. With ranks, switch rank 0: native ranks (``native_ranks``) send its
        decision with each step; a Gloo group (``groups``) cannot tell its other ranks."""
        if on and not self.speculative_tokens:
            raise ValueError("drafting needs a runner built with draft_tokens (DSpark)")
        if self.groups is not None and self.nranks > 1:
            raise NotImplementedError(
                "the drafting switch needs native ranks: the other ranks of a Gloo group cannot learn it"
            )
        if self.native_ranks is not None and self.rank > 0:
            raise ValueError("only rank 0 switches drafting: the other ranks take its decision with each step")
        if self.executor is None:
            raise RuntimeError("attach the cache before switching drafting")
        self.executor.drafting = bool(on)

    def _sync_speculation(self) -> None:
        """The native executor's acceptance counters into the shared SpeculativeStats."""
        if getattr(self, "executor", None) is not None:
            s = self._speculation
            s.blocks, s.drafts, s.accepted, s.emitted = self.executor.speculation

    @property
    def speculative_stats(self) -> dict[str, int | float]:
        self._sync_speculation()
        return self._speculation.snapshot(include_draft_tokens=True)

    def configure_metrics(self, *, enabled: bool = True) -> None:
        """Speculation counters always run, so there is nothing to switch on."""

    def metrics_snapshot(self) -> RunnerMetrics:
        """This rank's cumulative observations: the executor's speculation counters, plus the vision
        work of this rank's tower. Every tensor-parallel rank runs the same tower, so every rank
        reports the same image count and seconds. The counts come from the tower itself
        (``VisionTower.counts``), which times only its launches: a repeat that the align cache
        answers with a copy adds neither an image nor a second (story 07), and
        ``vision_cache_hits`` shows those answers."""
        self._sync_speculation()
        native = self._executor_metrics()
        tower = getattr(self.model, "vision", None)
        hits, images, seconds = tower.counts() if tower is not None else (0, 0, 0.0)
        return RunnerMetrics(
            forward_execution_seconds=native.forward_execution_seconds,
            spec_draft_tokens=self._speculation.drafts,
            spec_accepted_tokens=self._speculation.accepted,
            spec_verify_rows=self._speculation.blocks,
            vision_images=images,
            vision_seconds=seconds,
            vision_cache_hits=hits,
            dp_attention_sync_wait_seconds=native.dp_attention_sync_wait_seconds,
        )

    def bind_resources(self, resources) -> None:
        self._binding.bind_resources(resources)

    @property
    def compiles_after_start(self) -> int:
        return self.device.compile_count - self.compiles_at_start


    def _check_region(self, plan) -> None:
        """Story 20: a backstop assertion. After the scheduler runs one media-carrying request per
        prefill step, a step's row sum is one request's row sum, so this can no longer fire for a
        legal request. It stays as the one guard that survives a bug in that rule.

        The region is one buffer of `MAXLL` rows that a step's images stack into (`VisionTower.meta`),
        so the bound this check states is the sum over the step, never one request's rows. Both bounds
        now coincide: `crates/resin-core/src/scheduler.rs::cohort_identity` gives an item whose
        `prefill_alone` answers true — a request whose submission carried a media payload — a prefill
        cohort of exactly itself, and
        `build_plan` refuses a prefill plan that carries two such requests. `plan.media` for one
        request is that request's images, so the sum over the step is the sum over the request, and
        story 17's admission check (`crates/resin-recipe/src/media/deepseek.rs::check_align_rows`) is
        the only bound that can refuse a client. Story 18 put this sum here because admission sees one
        request at a time; that reasoning still holds as an assertion, because a request whose own
        images overflow the region is still refused (story 17), and this catches the case the scheduler
        rule should have prevented.

        The scheduler keys off the media payload rather than off `atomic_prefill_spans`, which matters
        for this model in particular: DeepSeek-V4.1 media reports empty `token_spans`, because its
        image tokens may be split across prefill chunks, so the spans field would have said "text"
        about every image request and this guard would have kept firing.

        Check a prefill step, and only a prefill step, because only a step that reaches an image's token
        span puts that image's rows in the region or reads them back. A decode step's one token sits
        past its prompt, and the merge lists an image only where its span overlaps the step's positions
        (`media_table`: `start < pos0 + real && start + span > pos0`, `pos0` being the row's context
        length, crates/resin-gaudi/src/ds41/mod.rs:854-861), so a decode step merges nothing and the rows
        an earlier prefill staged go unread. `plan.media` carries an image for its row in either phase
        (`build_plan` pushes the request's payload per row whatever the phase,
        resin-core/src/engine.rs:2742, and `from_core` puts each payload's media in the plan,
        resin-py/src/planning.rs:8-12), so a decode step of a conversation that had an image does arrive
        carrying it, and refusing on the sum there would break story 05: an image stays in the
        conversation long past the region's row count. So the phase decides, never the media. A decode
        step of 1200 such rows is ordinary (a batch of two 600-row image requests, decoding) and must
        pass, which the phase test above is for: the scheduler's rule is a prefill rule, and its decode
        cohorts still key on `batch_key` alone.

        Why the enqueue call also runs it: the Engine enqueues a plan only when it kept it as a
        continuation (lib.rs:1446-1451), and it keeps one only over the rows of the batch already in
        flight, none of them terminal (`retain_continuation`, resin-core/src/engine.rs:1185-1199), whose
        prefill this Engine already ran. A plan with an image to pack is not one it may enqueue, and the
        executor's own `enqueue` runs such a plan synchronously instead: the `sync` test includes
        `p.media.iter().any(Option::is_some)` and goes to `forward_native` (gaudi_ds41.rs:2211-2221), and
        `forward_native` answers to `_forward_vision` whenever Python drives the step. A step the
        enqueue call takes can add no row the step before it did not already add. It runs the check
        anyway, so a change to either of those two facts cannot open the path silently.

        Refuse before any device work, so a refused step launches nothing and changes nothing (story
        14, story 15), and name the two counts. A plain `ValueError` is a step refusal: the step gate
        votes it across the ranks and the Engine restores the cohort. It should never fire while the
        scheduler gives a media-carrying request a prefill step of its own.
        """
        if plan is None or plan.phase == BatchPhase.DECODE:
            return
        rows = region_rows(plan.media)
        if rows > MAXLL:
            raise ValueError(
                f"the step's images need {rows} aligner rows, past the "
                f"{MAXLL} the vision region holds"
            )

    def _forward_vision(self, plan):
        # A vision plan's step: every rank runs the tower on the plan's images (each computes the
        # same aligner rows, so nothing is exchanged), tells the fill where the spans are, and
        # hands the plan to the native executor (which refuses media it was not told about). The
        # tower counts its own work (story 11) and answers a repeated image from its align cache
        # with one copy, which the metrics show as a cache hit and no tower time (story 07).
        #
        # This is the only place that puts a step's images in the aligner region. `VisionTower.forward`
        # is the only Python writer of `vit.align` (the `d2d` at its end, into the columns `meta` gave
        # the image), it is reached only from `VisionTower.run`, and this runner call is the only call
        # of `run` in the repository. The one other writer is a follower rank's side graph
        # (`forward_native`, gaudi_ds41.rs:1113-1120), and its rows arrive in the driver's step frame
        # (`apply_vision`, :2346, from `lead`, :2304), which the driver fills from the `set_media`
        # bytes this call staged: a follower packs nothing of its own.
        self._check_region(plan)
        if any(image is not None for image in plan.media):
            # one launch per image, each writing its own region rows (story 04 keeps them distinct)
            meta = self.model.vision.run(plan.media)
            self.executor.set_media(meta, self.model.vision.snapshot(meta))
        else:
            self.executor.set_media([])
        return self.executor.forward(plan)

    def _enqueue_vision(self, plan, *, feedback=None):
        """The runner's ``enqueue``: the region check, then the executor's own. A bound attribute, so
        every caller reaches the check — the Engine's `enqueue` (lib.rs:1456), its continuation
        (`:1367-1371`), `enqueue_distributed` below, and the coordinated replica that picks
        `enqueue_distributed` over `enqueue` (`resin/backend/distributed.py:194-197`)."""
        self._check_region(plan)
        return self.executor.enqueue(plan, feedback=feedback)

    def enqueue_distributed(self, plan, context, *, prepared=None, feedback=None):
        """``enqueue`` on every rank of the replica (tensor parallel: the same plan)"""
        if plan is None:
            return None
        return self.enqueue(plan, feedback=feedback)

    def forward_distributed(
        self, plan, context, *, prepared=None
    ) -> ForwardOutput | None:
        """Tensor parallel only: every rank of the replica runs the same plan."""
        return None if plan is None else self.forward(plan)

    def release(self, sequence_ids: list[int]) -> None:
        self._context.release(sequence_ids)

    def serve(self) -> int:
        """A follower rank (``native_ranks`` above rank 0): make the steps that rank 0 sends, until it closes the
        group. Returns the runner calls made."""
        return self.executor.serve()

    def close(self) -> None:
        if self.native_ranks is not None and self.rank == 0 and self.executor is not None:
            self.executor.close()  # the followers stop serving
        if self.nranks > 1:
            self.device.lib.rg_ccl_destroy()
        self.device.close()


class _NativeStats(SpeculativeStats):
    """``SpeculativeStats`` whose benchmark acceptance (``BenchmarkRunner``'s ``accepted_drafts``) goes to the native
    executor, which accepts the drafts."""

    def __init__(self, executor, stats: SpeculativeStats) -> None:
        super().__init__(stats.draft_tokens)
        self._executor = executor

    @property
    def benchmark_accepted_drafts(self) -> int | None:
        return self._executor.fixed_acceptance

    @benchmark_accepted_drafts.setter
    def benchmark_accepted_drafts(self, value: int | None) -> None:
        if getattr(self, "_executor", None) is not None:
            self._executor.fixed_acceptance = value


