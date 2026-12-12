# DiagnosisLoops -- the driver-side facade the trainer holds.
# Wires: engine records -> SlopeTracker (online price refit, "loop B") -> engine.set_weights;
#        engine off-table pool -> ErrorTableManager ("loop C", table growth; frozen in the
#        paper via table.freeze=True) -> engine.reload_table;
#        engine step stats -> DiagnosisMonitors (logging only).
# Prices/table change only BETWEEN batches: a refit after update u takes effect at u+1.
from __future__ import annotations

import json
import logging
import os
from typing import Dict, Optional

from .slope_tracker import SlopeTracker, SlopeConfig, records_from_engine
from .table_manager import (ErrorTableManager, TableConfig,
                            DiagnosisMonitors, MonitorConfig)
from .prompts import _cfg_get as cfg_get

logger = logging.getLogger(__name__)


def _sub(cfg, key) -> dict:
    node = cfg_get(cfg, key, None)
    if node is None:
        return {}
    if isinstance(node, dict):
        return dict(node)
    try:
        from omegaconf import OmegaConf
        return dict(OmegaConf.to_container(node, resolve=True))
    except Exception:
        return {k: node[k] for k in node} if hasattr(node, "__iter__") else {}


class DiagnosisLoops:
    """Constructed in the trainer after init_workers (engine already exists).
    Call on_step_end(...) once per global step, after validation."""

    def __init__(self, config, engine):
        self.config = config
        self.cfg = config.algorithm.diag
        self.engine = engine
        self.diag_dir = engine.dump_dir

        scfg_kwargs = {k: v for k, v in _sub(self.cfg, "slope").items()
                       if k in SlopeConfig.__dataclass_fields__}
        scfg = SlopeConfig(export_dir=self.diag_dir, **scfg_kwargs)
        # the tracker's key space follows the engine's price table -- the table's L1 ids
        # in l1 mode, the frozen pricing classes in l2 mode (score.level=l2)
        _keys = list(engine.weights.l1_ids)
        beta0 = dict(engine.weights.beta) if engine.weights.beta else \
            {g: -1.0 for g in _keys}
        self.slope = SlopeTracker(_keys, beta0, scfg)
        self.slope.export()

        tcfg_kwargs = {k: v for k, v in _sub(self.cfg, "table").items()
                       if k in TableConfig.__dataclass_fields__}
        tcfg = TableConfig(table_path=str(self.cfg.table_path),
                           export_dir=self.diag_dir, **tcfg_kwargs)
        client = None
        if tcfg.inductor == "frontier":
            try:
                from .diagnose import _FrontierClient
                client = _InductorAdapter(_FrontierClient({
                    "model": tcfg.inductor_model or None, "num_workers": 1,
                    "temperature": tcfg.inductor_temperature,
                    "max_tokens": tcfg.inductor_max_tokens}))
            except Exception as exc:            # noqa: BLE001
                logger.warning("inductor client unavailable (%s); table induction disabled", exc)
                tcfg.inductor = "none"
        self.table = ErrorTableManager(tcfg, frontier_client=client)

        mcfg_kwargs = {k: v for k, v in _sub(self.cfg, "monitor").items()
                       if k in MonitorConfig.__dataclass_fields__}
        self.monitors = DiagnosisMonitors(MonitorConfig(export_dir=self.diag_dir, **mcfg_kwargs))

        w = cfg_get(self.cfg, "weights", {})
        self.online_update = bool(cfg_get(w, "online_update", True))
        self.outcome_max = float(cfg_get(self.cfg, "outcome_max", 10.0))

    # ------------------------------------------------------------ per step
    def on_step_end(self, global_step: int,
                    val_success_rate: Optional[float] = None,
                    lambda_t: float = 0.0) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        stats = self.engine.last_step_stats
        if stats is None:
            return metrics

        # loop B: intake this step's records, maybe refit, push weights to engine
        _l2mode = getattr(self.engine, "score_level", "l1") == "l2"
        recs = records_from_engine(
            self._latest_records(), self.slope.l1_ids, outcome_max=self.outcome_max,
            feature_key=("x_l2" if _l2mode else "x"),
            rate_norm=bool(cfg_get(_sub(self.cfg, "score"), "rate_norm", True)) if _l2mode else False)
        metrics.update(self.slope.add_batch(int(global_step), recs))
        ver = self.slope.maybe_refit(int(global_step))
        if ver is not None:
            metrics["slope/refit_step"] = float(global_step)
            # no_fit must not push: it would overwrite the weights FILE's w (custom
            # |beta|·sd normalization) with the tracker's beta-derived rescale, which
            # would silently reprice classes that were not actually refit this step.
            if self.online_update and getattr(self.slope, "last_fit_model", "no_fit") != "no_fit":
                self.engine.set_weights(self.slope.current_weights(), self.slope.version)
        metrics.update(self.slope.metrics())

        # loop C: accounting + triggered induction; table changes reload the engine view
        # table.freeze=True pins the error universe for the whole run — the
        # frozen L2 set is the pricing space; off_table is still LOGGED (monitors) but
        # never grows the table (no new entries added).
        off_rate = self.engine.offtable_hist[-1][1] if self.engine.offtable_hist else 0.0
        if bool(cfg_get(_sub(self.cfg, "table"), "freeze", False)):
            metrics["table/frozen"] = 1.0
            metrics["table/off_rate"] = float(off_rate)
        else:
            pending = self.engine.offtable_entries_window(
                int(cfg_get(_sub(self.cfg, "table"), "max_items_per_induction", 200)))
            metrics.update(self.table.record_step(int(global_step), off_rate, pending))
            self.engine.consume_offtable(len(pending))
            ind = self.table.maybe_induce(int(global_step), on_new_l1=self._on_new_l1)
            if ind:
                metrics.update(ind)
                if ind.get("table/induction_ran"):
                    self.engine.reload_table(raw=self.table.raw)

        # monitors
        metrics.update(self.monitors.update(stats, int(self.slope.sign_alarm.sum()),
                                            val_success_rate, lambda_t))
        return metrics

    def _latest_records(self):
        return self.engine.records[-1][1] if self.engine.records else []

    def _on_new_l1(self, l1_id: str, beta0: float) -> None:
        self.slope.add_class(l1_id, beta0)
        self.engine.weights.add_l1(l1_id)

    @property
    def penalty_paused(self) -> bool:
        return self.monitors.penalty_paused

    # ------------------------------------------------------- checkpointing
    def save(self, global_step_folder: str) -> None:
        d = os.path.join(global_step_folder, "diagnosis")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "slope_state.json"), "w") as f:
            json.dump(self.slope.state_dict(), f)
        with open(os.path.join(d, "table_state.json"), "w") as f:
            json.dump(self.table.state_dict(), f, ensure_ascii=False)
        with open(os.path.join(d, "monitor_state.json"), "w") as f:
            json.dump(self.monitors.state_dict(), f)
        with open(os.path.join(d, "fallback_state.json"), "w") as f:
            json.dump(self.engine.fallback.state_dict(), f)

    def load(self, global_step_folder: str) -> None:
        d = os.path.join(global_step_folder, "diagnosis")
        if not os.path.isdir(d):
            return
        try:
            self.slope.load_state_dict(json.load(open(os.path.join(d, "slope_state.json"))))
            self.table.load_state_dict(json.load(open(os.path.join(d, "table_state.json"))))
            self.monitors.load_state_dict(json.load(open(os.path.join(d, "monitor_state.json"))))
            self.engine.fallback.load_state_dict(json.load(open(os.path.join(d, "fallback_state.json"))))
            self.engine.reload_table(raw=self.table.raw)
            if self.online_update:
                self.engine.set_weights(self.slope.current_weights(), self.slope.version)
            self.slope.export()
        except FileNotFoundError as exc:
            logger.warning("partial diagnosis state at %s: %s", d, exc)


class _InductorAdapter:
    """ErrorTableManager expects .complete(messages, temperature, max_tokens) -> str."""

    def __init__(self, frontier):
        self.frontier = frontier

    def complete(self, messages, temperature=0.0, max_tokens=4096) -> str:
        self.frontier.temperature = float(temperature)
        self.frontier.max_tokens = int(max_tokens)
        return self.frontier._one(messages)
