"""`psg_block` benchmark adapter: run an evaluation block exactly as PSG (arXiv 2611.32206,
github.com/QZhang2111/psg evaluation/blocks/<block>/block.json) defines it, in the LIBERO-PRO venv.

A block fixes the benchmark files (bddl + init, by path and sha256), the instruction of every task, the start states,
the step limit and each task's Reach target. The blocks run here are the ones whose files the LIBERO-PRO install
carries (`L-*`: LIBERO @ 8f1084e3, byte-identical in LIBERO-PRO; `PP-*` position; `PT-*` task; `OS-G`): every file's
sha256 is checked against the block before a unit runs. Battery job:

    - benchmark: psg_block
      suite: PP-O                  # the block name (file kvmask/guide/psg_blocks/<block>.json)
      perturbation: psg
      start_states: 0-49           # default: the block's own
      tasks: 0-9                   # default: every task of the block

Records = the libero_pro worker's (success = the block's bddl goal, early stop at it) + `block`, `block_task`,
`reach_rule`, `reach_target`; Reach itself is computed from the recorded first close / first contact by
kvmask/guide/reach.py (PSG reach-2 rule). Episode seed = common.episode_seed(seed, 0, block task, start state).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from bench.core.adapters import Context, JobPlan
from bench.core.records import read_jsonl

from . import catalog
from .adapter import LiberoProAdapter, _parse_range, _video_cap

BLOCKS_DIR = Path(__file__).resolve().parents[2] / "kvmask" / "guide" / "psg_blocks"
PRO_BLOCKS = ("L-S", "L-O", "L-G", "L-L", "PP-S", "PP-O", "PP-G", "PT-S", "PT-O", "PT-G", "OS-G",
              # PRO axes PSG does not report (gen_psg_blocks_extra.py): object / semantic / environment
              "PO-S", "PO-O", "PO-G", "PS-S", "PS-O", "PS-G", "PE-S", "PE-O", "PE-G")
PLUS_BLOCKS = ("PL", "PX-CAM", "PX-ROB", "PX-LAN", "PX-LIT", "PX-TEX", "PX-NOI")  # Plus: layout + the other 6
_sha: dict[str, str] = {}


def load_block(name: str) -> dict[str, Any]:
    return json.loads((BLOCKS_DIR / f"{name}.json").read_text())


def sha256(path: Path) -> str:
    k = str(path)
    if k not in _sha:
        _sha[k] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _sha[k]


def block_entry(root: Path, block: dict[str, Any], task: dict[str, Any], check: bool = True) -> dict[str, Any]:
    """A libero_pro worker entry for one block task (files from the LIBERO-PRO root, sha256-checked)."""
    bddl, init = root / "bddl_files" / task["bddl"], root / "init_files" / task["init"]
    # LIBERO-Plus camera / robot / noise / language variants: the env gets the registered name (ControlEnv strips the
    # _view_..._initstate_..[_noise_..] suffix itself); `bddl_file` is the file it then reads (checked here)
    real = root / "bddl_files" / task.get("bddl_file", task["bddl"])
    if check:
        for p, want in ((real, task.get("bddl_sha256")), (init, task.get("init_sha256"))):
            if not p.exists():
                raise FileNotFoundError(f"{block['block']} task {task['index']}: {p} missing")
            if want and sha256(p) != want:
                raise ValueError(f"{block['block']} task {task['index']}: {p} sha256 differs from the block")
    reach = task.get("reach") or {}
    return {
        "suite": block.get("base_suite") or block["benchmark"]["suite"],
        "task_id": int(task["index"]),
        "task_name": task["task"],
        "axis": "psg",
        "level": block["block"],
        "dir": str(Path(task["bddl"]).parent),
        "bddl": str(bddl),
        "init": str(init),
        "init_source": "block",
        "orig_bddl": str(bddl),
        "instruction_original": task["instruction"],
        "pro_instruction_original": task["instruction"],
        "instruction_given": task["instruction"],
        "instruction_bddl": catalog.bddl_language(real) if real.exists() else None,
        "dual": False,  # the block's own goal, early stop at it (PSG: stop = predicate)
        "goal_changed": False,
        "block": block["block"],
        "dimension": block.get("dimension") or {"PP": "position", "PT": "task", "OS": "position", "CF": "language",
                      "PO": "object", "PS": "language", "PE": "environment"}.get(block["block"].split("-")[0], "none"),
        "reach_rule": reach.get("rule"),
        "reach_target": reach.get("target"),
        **({"predicate": task["predicate"], "training_condition": task.get("training_condition")}
           if task.get("predicate") else {}),
        # OS-G: the requested object is moved to the block's place after the start state is loaded (sim.ProEnv.reset)
        **({"relocate": task["relocate"], "place": task.get("place")} if "relocate" in task else {}),
    }


class PsgBlockAdapter(LiberoProAdapter):
    name = "psg_block"
    suites = PRO_BLOCKS
    job_keys = frozenset({"start_states", "id_suffix"})

    def root(self) -> Path:
        return catalog.pro_root()

    def python(self) -> Path:
        return catalog.pro_python()

    def bench_version(self, ctx: Context) -> str:
        return "libero-pro-mock" if ctx.backend == "mock" else catalog.bench_version(self.root())

    def worker_cmd(self, ctx: Context) -> list[str]:
        import sys

        worker = str(Path(__file__).with_name("worker.py"))
        if ctx.backend == "mock":
            return [sys.executable, worker]
        if not self.python().exists():
            raise SystemExit(f"{self.python()} missing (bench/libero_pro/setup_venv.sh / setup_cf_venv.sh)")
        return [str(self.python()), worker]

    def catalog(self, suite: str | None = None) -> list[dict[str, Any]]:
        from bench.core.catalog import entry

        out = []
        for b in [suite] if suite else list(PRO_BLOCKS):
            blk = load_block(b)
            e = entry("psg_block", b, "perturbation", "psg", description=blk.get("title", b),
                      count=len(blk["tasks"]), tasks=list(range(min(10, len(blk["tasks"])))))  # fmt: skip
            e["missing"] = [] if self.root().exists() and self.python().exists() else [f"{self.name} install"]
            out.append(e)  # type: ignore[arg-type]
        return out

    def _job(self, job: dict[str, Any], ctx: Context) -> dict[str, Any]:
        job = {**job, **{k: v for k, v in ctx.overrides.items() if v is not None}}
        blk = load_block(job["suite"])
        starts = _parse_range(job.get("start_states") or blk["start_states"])
        if ctx.overrides.get("episodes"):
            starts = starts[: int(ctx.overrides["episodes"])]
        tasks = _parse_range(job["tasks"]) if job.get("tasks") is not None else [t["index"] for t in blk["tasks"]]
        return {
            **job,
            "axis": "psg",
            "levels": [blk["block"]],
            "task_ids": tasks,
            "starts": starts,
            "episodes": len(starts),
            "instruction_source": "block",
            "init_source": "block",
            "max_steps": int(job.get("max_steps") or blk["rollout"]["max_steps"]),
            "repeat": 0,
            "seed": int(job.get("seed", blk["seeds"][0])),
            "block": blk,
        }

    def job_id(self, job: dict[str, Any]) -> str:
        # id_suffix: several jobs of one block in a battery (e.g. an episode subset, one job per (task, start))
        return f"psg-{job['suite']}" + (f"-{job['id_suffix']}" if job.get("id_suffix") else "")

    def plan(self, job: dict[str, Any], ctx: Context) -> JobPlan:
        j = self._job(job, ctx)
        jid = self.job_id(job)
        jdir = ctx.job_dir(jid)
        root = self.root()
        blk = j["block"]
        by_idx = {int(t["index"]): t for t in blk["tasks"]}
        done = {(r["task_id"], r["init_idx"]) for r in read_jsonl(jdir / "episodes.jsonl")}
        per_ep = 0.8 * j["max_steps"] + 10
        units = []
        for t in j["task_ids"]:
            e = block_entry(root, blk, by_idx[t], check=root.exists())
            pending = sum((t, i) not in done for i in j["starts"])
            units.append({
                "unit_id": f"{jid}/t{t:02d}", "job_id": jid, "job_dir": str(jdir), "benchmark": self.name,
                "suite": e["suite"], "axis": "psg", "level": blk["block"], "task_id": t, "entry": e,
                "starts": j["starts"], "episodes": len(j["starts"]), "n_episodes": len(j["starts"]),
                "n_pending": pending, "est_steps": pending * per_ep,
            })  # fmt: skip
        return JobPlan(job_id=jid, units=units, n_episodes=sum(u["n_episodes"] for u in units),
                       n_pending=sum(u["n_pending"] for u in units),
                       est_steps=sum(u["est_steps"] for u in units), info={"job": j})  # fmt: skip

    def prepare(self, job: dict[str, Any], plan: JobPlan, ctx: Context, hello: dict[str, Any]) -> None:
        j = plan.info["job"]
        jdir = ctx.job_dir(plan.job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        ex = hello["exec"]
        bv = self.bench_version(ctx)
        identity = {
            "benchmark": self.name, "bench_version": bv, "block": j["block"]["block"],
            "ckpt_id": ctx.ckpt["ckpt_id"], "checkpoint": ctx.ckpt["path_or_hub"], "seed": j["seed"],
            "max_steps": j["max_steps"], "env_hw": list(hello["image_hw"]),
            "n_action_steps": int(hello["n_action_steps"]), "backend": ctx.backend,
            **{k: ex[k] for k in ("exec_mode", "gpu", "torch", "cuda")}, "via": "policy_server",
        }  # fmt: skip
        meta_path = jdir / "run_meta.json"
        prev = json.loads(meta_path.read_text()) if meta_path.exists() else None
        if prev is not None:
            diff = {k: (prev["identity"].get(k), v) for k, v in identity.items() if prev["identity"].get(k) != v}
            if diff:
                raise SystemExit(f"{jdir} was written with another configuration (old, new): {diff}")
        meta = {
            "identity": identity, "benchmark": self.name, "bench_version": bv, "bench_run": ctx.run_dir.name,
            "model": ctx.ckpt["ckpt_id"], "block": j["block"]["block"], "tasks": j["task_ids"],
            "start_states": j["starts"], "pro_root": str(self.root()),
            "policy_server": {k: v for k, v in hello.items() if k not in ("inference", "ok")},
            "created": (prev or {}).get("created") or time.strftime("%Y-%m-%dT%H:%M:%S"),
        }  # fmt: skip
        meta_path.write_text(json.dumps(meta, indent=2, default=str))
        plan.info["unit_common"] = {
            "model": ctx.ckpt["ckpt_id"], "ckpt": ctx.ckpt["path_or_hub"], "seed": j["seed"], "repeat_idx": 0,
            "max_steps": j["max_steps"], "video_cap": _video_cap(j.get("video", "first:1")),
            "env_hw": int(hello["image_hw"][0]), "backend": ctx.backend, "bench_version": bv,
            "instruction_source": "block", "init_source": "block", "pro_root": str(self.root()),
            "requires_step": bool(hello.get("requires_step")),
        }  # fmt: skip


CF_DIR = Path(os.environ.get("LIBERO_CF_DIR", "/data3/woosung/envs/libero_cf"))


class PsgBlockCfAdapter(PsgBlockAdapter):
    """PSG's LIBERO-CF blocks (CF-S, CF-O, CF-OOD) in the LIBERO-CF venv (setup_cf_venv.sh): stop at any of the
    block's stop predicates, success = its success predicate; `training_condition_met` = did the training task."""

    name = "psg_block_cf"
    suites = ("CF-S", "CF-O", "CF-OOD")

    def root(self) -> Path:
        return CF_DIR / "libero_cf_src" / "libero" / "libero"

    def python(self) -> Path:
        return CF_DIR / "libero_cf" / "bin" / "python"

    def catalog(self, suite: str | None = None) -> list[dict[str, Any]]:
        from bench.core.catalog import entry

        out = []
        for b in [suite] if suite else list(self.suites):
            blk = load_block(b)
            e = entry(self.name, b, "perturbation", "psg", description=blk.get("title", b),
                      count=len(blk["tasks"]), tasks=[int(t["index"]) for t in blk["tasks"]])  # fmt: skip  (CF-S / CF-OOD: 15)
            e["missing"] = [] if self.root().exists() and self.python().exists() else [f"{self.name} install"]
            out.append(e)  # type: ignore[arg-type]
        return out


PLUS_ROOT = Path(os.environ.get("SC_LIBERO_PLUS_ROOT", "/data3/woosung/envs/libero_plus"))
PLUS_SHA = "4976dc3"


class PsgBlockPlusAdapter(PsgBlockAdapter):
    """PSG's LIBERO-Plus Layout block (PL: 1,525 layout variants of the 40 LIBERO tasks, start state 0) on the
    LIBERO-Plus install at $SC_LIBERO_PLUS_ROOT, run by the LIBERO-PRO venv's python through plus_worker.py (the
    fork + its extra deps bootstrapped in front of the PRO venv's libero). Instruction = the base task's language,
    step limit = the task's base suite's (220 / 280 / 300 / 520), stop = the bddl goal, as the block defines.

    Battery job: {benchmark: psg_block_plus, suite: PL, perturbation: psg[, tasks: 0-99]}"""

    name = "psg_block_plus"
    suites = PLUS_BLOCKS

    def root(self) -> Path:
        return PLUS_ROOT / "LIBERO-plus" / "libero" / "libero"

    def python(self) -> Path:
        return catalog.pro_python()

    def bench_version(self, ctx: Context) -> str:
        if ctx.backend == "mock":
            return "libero-plus-mock"
        from bench.render_fix import fix_tag

        tag = fix_tag(self.root() / "assets")
        return f"libero-plus-{PLUS_SHA}" + ("" if tag == "raw" else f"/{tag}")

    def worker_cmd(self, ctx: Context) -> list[str]:
        cmd = super().worker_cmd(ctx)
        if ctx.backend == "mock":
            return cmd
        return [cmd[0], str(Path(__file__).with_name("plus_worker.py"))]

    def catalog(self, suite: str | None = None) -> list[dict[str, Any]]:
        from bench.core.catalog import entry

        out = []
        for b in [suite] if suite else list(self.suites):
            blk = load_block(b)
            e = entry(self.name, b, "perturbation", "psg", description=blk.get("title", b),
                      count=len(blk["tasks"]), tasks=list(range(len(blk["tasks"]))))  # fmt: skip
            e["missing"] = [] if self.root().exists() and self.python().exists() else [f"{self.name} install"]
            out.append(e)
        return out  # type: ignore[return-value]

    def _job(self, job: dict[str, Any], ctx: Context) -> dict[str, Any]:
        blk = load_block(job["suite"])
        if blk["rollout"].get("max_steps") is None:  # per task (base suite's limit)
            job = {**job, "max_steps": job.get("max_steps") or max(int(t["max_steps"]) for t in blk["tasks"])}
        return super()._job(job, ctx)

    def plan(self, job: dict[str, Any], ctx: Context) -> JobPlan:
        p = super().plan(job, ctx)
        by_idx = {int(t["index"]): t for t in p.info["job"]["block"]["tasks"]}
        forced = job.get("max_steps")
        for u in p.units:
            t = by_idx[u["task_id"]]
            u["max_steps"] = int(forced or t["max_steps"])
            u["suite"] = u["entry"]["suite"] = t["base_suite"]
            u["entry"]["dimension"] = p.info["job"]["block"].get("dimension", "layout")
            u["entry"]["family"] = t.get("family")
            u["entry"]["moves_target"] = t.get("moves_target")
            u["entry"]["detail"], u["entry"]["difficulty_level"] = t.get("detail"), t.get("difficulty_level")
            u["est_steps"] = u["n_pending"] * (0.8 * u["max_steps"] + 10)
        p.est_steps = sum(u["est_steps"] for u in p.units)
        return p
