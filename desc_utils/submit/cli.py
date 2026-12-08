"""``python -m desc_utils.submit {submit,cancel,status,cost,nbo-json,fetch-weights,prepare-task,orca-task,gxtb-task}``."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from bceg.provenance import ParamsMismatch, check_or_write

from desc_utils.submit import records, slurm, template
from desc_utils.submit.cancel import print_cancel, this_job_cancelled
from desc_utils.submit.config import Config
from desc_utils.submit.cost import print_cost
from desc_utils.submit.source import Ensembles
from desc_utils.submit.status import print_status
from desc_utils.submit.tasks import CANCELLED_AT_START, prepare_molecule, run_orca_chunk, run_orca_conformer

SKIP_STATES = {"complete", "in_progress"}


def cmd_submit(args) -> int:
    try:
        cfg = Config.load(args.config)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2
    problems = slurm.check_partitions(cfg)
    if problems:
        print("CONFIG ERROR:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    if args.rerun_completed and cfg.dft_engine != "gxtb":
        print("CONFIG ERROR: --rerun-completed is for dft.engine: gxtb only (an ORCA rerun is hours per "
              "conformer and its runner appends to the previous output)", file=sys.stderr)
        return 2
    lib = cfg.library_dir
    lib.mkdir(parents=True, exist_ok=True)

    # 1. the library's compared settings: written once, refused ever after if they differ
    #    (two exceptions: more replicates, and a dft block whose level of theory was not set yet, see accepted_change)
    try:
        verdict = check_or_write(cfg.library_params_path(), cfg.params(),
                                 rename_hint="Different settings mean a different library_dir.", write=not args.dry_run)
    except ParamsMismatch as exc:
        verdict = accepted_change(cfg.library_params_path(), cfg.params(), write=not args.dry_run)
        if verdict is None:
            print(f"REFUSED\n{exc}", file=sys.stderr)
            return 2
    print(f"library {lib} ({verdict} params.json)")
    print("pipeline: " + pipeline_line(cfg))

    # 2. which molecules need work, from the records
    source = Ensembles(cfg)
    molecules = source.molecules()
    tasks: list = []
    problems: list = []
    if cfg.run_bceg:
        tasks, problems = source.pending_tasks(force=args.force)
    bceg_pending = {getattr(t, "inchikey", None) for t in tasks}
    selected, skipped = [], []
    for i, mol in enumerate(molecules):
        meta = records.load_metadata(lib, mol.inchikey)
        state, reason = records.molecule_state(meta)
        # A molecule whose prepare is still "queued" while bceg has work for it again: that prepare array
        # waited on the previous bceg jobs, so it has run (or died) already. Queue a new one behind the
        # new bceg jobs; prepare_molecule is idempotent, so an old array still pending does no harm.
        waiting_on_bceg = (state == "in_progress" and not (meta.get("conformers") or {})
                           and mol.inchikey in bceg_pending)
        # A molecule prepared with fewer replicates than the library now has: prepare it again, which adds
        # the new replicates' conformers after the existing conf_N and leaves the completed ones alone.
        n_prepared = (meta.get("orca_stage") or {}).get("n_replicates")
        fewer_replicates = bool(meta.get("conformers")) and (n_prepared or 1) < cfg.replicates
        # --rerun-completed takes the complete molecules again; one still in progress needs --force as always
        rerun = args.rerun_completed and state == "complete"
        if state in SKIP_STATES and not args.force and not waiting_on_bceg and not fewer_replicates and not rerun:
            skipped.append((mol, state, reason))
            continue
        # A molecule bceg makes no task for and has no ensemble of: the transformation does not apply to
        # it (or its script fails on it). bceg only warns; say so here, since prepare would only fail.
        if state == "absent" and mol.inchikey not in bceg_pending:
            progress = source.progress(mol)
            if progress["transformation"] != "done":
                why = progress["error"] or f"transformation {cfg.transformation_name} does not apply"
                skipped.append((mol, "not applicable", why))
                continue
        if waiting_on_bceg:
            reason = "prepare re-queued behind the new bceg job(s)"
        elif rerun and not args.force:
            reason = "--rerun-completed: its completed conformers run again"
        elif fewer_replicates and not args.force:
            reason = f"prepared with {n_prepared or 1} replicate(s), the library now has {cfg.replicates}"
        selected.append({"inchikey": mol.inchikey, "input_smiles": mol.input_smiles, "name": mol.name,
                         "state": state, "reason": reason, "smiles_line": i})
    for mol, state, reason in skipped:
        print(f"  skip  {mol.inchikey}  {state}: {reason}"
              + ("" if state in ("complete", "not applicable") else " (use --force)"))
    for m in selected:
        print(f"  {'new' if m['state'] == 'absent' else m['state']:>5}  {m['inchikey']}  {m['input_smiles']}"
              + (f"  ({m['reason']})" if m["state"] != "absent" else ""))

    if cfg.run_bceg:
        for p in problems:
            print(f"bceg PARAMS MISMATCH\n{p}", file=sys.stderr)
        if problems:
            return 2
        print(f"bceg: {len(tasks)} task(s) pending for this selection")
    print(f"orca: {'on' if cfg.orca_on else 'off'}; {len(selected)} molecule(s) to prepare, {len(skipped)} skipped")
    if selected or (cfg.run_bceg and tasks):
        check_queue_room(cfg, source, molecules, selected, len(tasks) if cfg.run_bceg else 0, args)
    if args.dry_run:
        return 0
    if not selected and not (cfg.run_bceg and tasks):
        print("Nothing to submit.")
        return 0

    # 3. freeze, then bceg, then the prepare array afterany bceg's jobs
    jobdir = lib / "_jobs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    frozen = cfg.freeze(jobdir)
    print(f"frozen config: {frozen.path}")
    bceg_ids: list[str] = []
    if cfg.run_bceg:
        try:
            bceg_ids = source.submit(jobdir, no_sbatch=args.no_sbatch, force=args.force)
        except (RuntimeError, ParamsMismatch) as exc:
            print(f"bceg submission failed: {exc}\nNothing was queued; the ORCA stage was not submitted. "
                  f"Fix the cause and run the same command again ({jobdir} can be deleted).", file=sys.stderr)
            return 1
        if bceg_ids:
            # stages 1-4 are queued for these molecules: say so in their records (status reads it until
            # bceg's own run records exist), whatever orca says
            by_key = {m.inchikey: (i, m) for i, m in enumerate(molecules)}
            for key in sorted(k for k in bceg_pending if k in by_key):
                i, mol = by_key[key]
                records.register_molecule(lib, key, {"smiles": mol.input_smiles, "smiles_line": i, "name": mol.name})
                records.update_metadata(lib, key, {"inchikey": key, "smiles": mol.input_smiles, "ensemble_stage": {
                    "status": "queued", "reason": "", "bceg_job_ids": bceg_ids, "submitted_at": records.now()}})
    if not cfg.orca_on:
        print("orca: off; ensembles only. Re-run with orca: on to refine them.")
        return 0
    if not selected:
        print("No molecule to prepare.")
        return 0
    for m in selected:
        records.register_molecule(lib, m["inchikey"], {"smiles": m["input_smiles"], "smiles_line": m["smiles_line"],
                                                       "name": m["name"]})
    script, _ = slurm.write_prepare_array(frozen, jobdir, [{"inchikey": m["inchikey"], "input_smiles": m["input_smiles"]}
                                                           for m in selected], force=args.force,
                                       rerun_completed=args.rerun_completed)
    if args.no_sbatch:
        print(f"prepare array written, not submitted: sbatch {script}")
        return 0
    job_id = slurm.sbatch(script, dependency=bceg_ids or None)
    for m in selected:
        records.update_metadata(lib, m["inchikey"], {
            "inchikey": m["inchikey"], "smiles": m["input_smiles"],
            "orca_stage": {"status": "queued", "reason": "", "prepare_job_id": job_id, "after_bceg_jobs": bceg_ids,
                           "submitted_at": records.now()}})
    print(f"prepare array {job_id} ({len(selected)} molecule(s))" + (f" after bceg jobs {', '.join(bceg_ids)}" if bceg_ids else ""))
    return 0


def elements_per_conformer_batch(cfg: Config) -> tuple[int, str]:
    """Conformers per stage-6 array element and the config key that sets it."""
    if cfg.dft_engine == "gxtb":
        return int(cfg.gxtb.get("batch_size") or 1), "dft.gxtb.batch_size"
    return int((cfg.orca_batch or {}).get("batch_size") or 1), "slurm.orca_batch.batch_size"


def check_queue_room(cfg: Config, source, molecules, selected: list[dict], n_bceg: int, args) -> dict:
    """Say how many jobs this submit adds to the queue and warn when that is more than the room left
    under the per-user submit limit (QOS ``MaxSubmitJobsPU``; every array element counts as one job).

    Past the limit sbatch refuses: the prepare tasks then record those conformers as ``deferred`` and
    they need a second ``submit``. The DFT count is an upper bound: it is taken before the energy window
    and the pruning method, and molecules whose ensemble does not exist yet are not counted."""
    per_element, key = elements_per_conformer_batch(cfg)
    by_key = {m.inchikey: m for m in molecules}
    n_conf = n_elements = n_unknown = 0
    if cfg.orca_on:
        for m in selected:
            n = source.progress(by_key[m["inchikey"]])["n_conformers"] if m["inchikey"] in by_key else None
            if n is None:
                n_unknown += 1
                continue
            confs = (records.load_metadata(cfg.library_dir, m["inchikey"]).get("conformers") or {}).values()
            kept = sum(1 for c in confs if ((c or {}).get("status") == "completed" and not args.rerun_completed)
                       or ((c or {}).get("status") in records.PENDING_CONFORMER and not args.force))
            left = max(int(n) - kept, 0)
            n_conf += left
            n_elements += -(-left // per_element)
    n_prepare = len(selected) if cfg.orca_on else 0
    total = n_prepare + n_bceg + n_elements
    line = (f"queue: this submit adds at most {total} job(s): {n_prepare} prepare, {n_bceg} bceg, "
            f"{n_elements} DFT array element(s) for {n_conf} conformer(s) ({per_element} per element, {key}), "
            f"before the energy window and pruning")
    if n_unknown:
        line += f"; {n_unknown} molecule(s) without an ensemble yet are not counted"
    limit, queued = slurm.submit_limit(), slurm.queued_count()
    out = {"total": total, "n_conformers": n_conf, "n_elements": n_elements, "limit": limit, "queued": queued}
    if limit is None or queued is None:
        print(line + "; submit limit unknown here (no sacctmgr/squeue), not checked")
        return out
    max_jobs, qos = limit
    room = max_jobs - queued
    print(line + f"; limit {max_jobs} (QOS {qos}), {queued} already queued, room {room}")
    if total <= room:
        return out
    fixed = n_prepare + n_bceg
    if room - fixed > 0 and n_conf:
        fit = -(-n_conf // (room - fixed))
        advice = (f"To fit now, set {key}: {max(fit, per_element + 1)} or more (fewer, larger elements), "
                  f"or wait for the queue to drain.")
    else:
        advice = "The queue has no room for this submit at all: wait for it to drain."
    print(f"WARNING: {total} job(s) is more than the {room} the submit limit leaves. sbatch will refuse the "
          f"arrays past the limit: their conformers are recorded as `deferred` and need re-submission (run "
          f"`orcadesc submit {args.config}` again once the queue has room; `orcadesc status` counts them). "
          f"{advice}", file=sys.stderr)
    return out


def level_of_theory_set(lot) -> bool:
    """Whether ``dft.level_of_theory`` is complete enough to render calcParam.inp (else no ORCA job can have run)."""
    try:
        template.validate_level_of_theory(lot)
    except (TypeError, KeyError):
        return False
    return True


def accepted_change(path: Path, params: dict, write: bool = True) -> str | None:
    """Accept a library whose only changes are a larger ``replicates`` and/or a ``dft`` block that replaces a
    level of theory not set yet (``{...}``, empty, missing keys); None for any other change.

    Replicates are pooled in order and conf_N numbers the pooled position, so the new replicates' conformers
    come after the existing conf_N: what was computed stays valid, the new conformers are prepared next to it.
    An unset level of theory cannot render calcParam.inp, so no ORCA job ran with it: the ensembles can be built
    first (``orca: off``) and the level of theory chosen afterwards.
    params.json is rewritten with the new values; the earlier ones are kept under ``replicates_history`` /
    ``dft_history``."""
    old = json.loads(path.read_text())
    before, after = dict(old.get("compared", {})), dict(params["compared"])
    n_old, n_new = before.pop("replicates", 1), after.pop("replicates", 1)
    if n_new < n_old:
        return None
    dft_old = before.get("dft") or {}
    if not level_of_theory_set(dft_old.get("level_of_theory")):
        before.pop("dft", None)
        after.pop("dft", None)
    dft_changed = dft_old != (params["compared"].get("dft") or {})
    if before != after or not (n_new > n_old or dft_changed):
        return None
    changes, out = [], dict(params)
    stamp = {"sha256": old.get("sha256"), "until": records.now()}
    if n_new > n_old:
        print(f"replicates {n_old} -> {n_new}: the library grows, existing conformers are kept")
        changes.append(f"replicates {n_old} -> {n_new}")
        out["replicates_history"] = old.get("replicates_history", []) + [{"replicates": n_old, **stamp}]
    elif "replicates_history" in old:
        out["replicates_history"] = old["replicates_history"]
    if dft_changed:
        print("dft: the level of theory was not set yet, the new dft block replaces it")
        changes.append("dft set")
        out["dft_history"] = old.get("dft_history", []) + [{"dft": dft_old, **stamp}]
    elif "dft_history" in old:
        out["dft_history"] = old["dft_history"]
    if write:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=2, sort_keys=True))
        tmp.replace(path)
    return ", ".join(changes)


def pipeline_line(cfg: Config) -> str:
    """One line naming the six stages as configured (printed by submit, kept in the logs)."""
    pre = cfg.pre_refinement
    pre_txt = pre["method"] if pre["method"] != "xtb" else f"xtb {pre['params']['gfn']}/{pre['params']['level']}"
    if pre["method"] == "uma":
        pre_txt = f"uma {pre['params'].get('model', 'uma-s-1p2')}"
    post = cfg.post_optimization
    post_txt = f"{post['refiner']} {cfg.lot}" if post else "none"
    ewin = cfg.ewin
    n_rep = cfg.replicates
    return (f"transformation {cfg.transformation_name} | pre_refinement {pre_txt} | conformer_search "
            f"{cfg.method_name} ({cfg.search['searcher']}, {n_rep} replicate{'s' if n_rep > 1 else ''}) | "
            f"post_optimization {post_txt} | pruning "
            f"{'none' if ewin is None else f'{ewin:g} kcal/mol'}"
            f"{'' if cfg.pruning_method is None else f' + {cfg.pruning_method}'} | dft {'on' if cfg.orca_on else 'off'}")


def cmd_fetch_weights(args) -> int:
    """Download the UMA weights into the Hugging Face cache (login node), so the jobs can run offline."""
    import os
    import sqlite3  # noqa: F401  -- the env's libstdc++ before torch's (bceg.refine.uma.load_env_runtime)
    if "SSL_CERT_FILE" not in os.environ:
        try:
            import certifi
            os.environ["SSL_CERT_FILE"] = certifi.where()   # conda's OpenSSL does not find the system CA store
        except ImportError:
            pass
    from bceg.refine.uma import point_fairchem_cache, weights_cache_dir
    cache = weights_cache_dir()
    point_fairchem_cache(cache)                 # before fairchem is imported
    from fairchem.core import pretrained_mlip
    if cache is None:
        print("WARNING: FAIRCHEM_CACHE_DIR is not set; fairchem will use its private ~/.cache/fairchem, which other "
              "users' jobs cannot read. Export FAIRCHEM_CACHE_DIR=<shared cache> first.", file=sys.stderr)
    print(f"fetching {args.model} into {cache or '~/.cache/fairchem'} ...")
    unit = pretrained_mlip.get_predict_unit(args.model, device="cpu", **({"cache_dir": cache} if cache else {}))
    print(f"ok: {args.model} loads ({type(unit).__name__}); the jobs can now run with HF_HUB_OFFLINE=1 and the same FAIRCHEM_CACHE_DIR")
    return 0


def cmd_cancel(args) -> int:
    try:
        print_cancel(Config.load(args.config), dry_run=args.dry_run)
    except RuntimeError as exc:
        print(f"CANCEL FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_status(args) -> int:
    print_status(Config.load(args.config))
    return 0


def cmd_cost(args) -> int:
    print_cost(Config.load(args.config), csv=args.csv)
    return 0


def cmd_nbo_json(args) -> int:
    """singlepoint.nbo -> singlepoint_nbo.json for conformers that already ran (``dft.nbo_json`` after the fact)."""
    from desc_utils.submit import nbo_json
    target = Path(args.target)
    if target.is_file():
        try:
            lib = Config.load(target).library_dir
        except (ValueError, KeyError, FileNotFoundError) as exc:
            print(f"CONFIG ERROR: {exc}", file=sys.stderr)
            return 2
    elif target.is_dir():
        lib = target
    else:
        print(f"ERROR: {target} is neither a library config nor a library directory", file=sys.stderr)
        return 2
    try:
        counts = nbo_json.backfill(lib, lowest_only=args.lowest, overwrite=args.overwrite, dry_run=args.dry_run,
                                   orca_2json=args.orca_2json, inchikeys=args.inchikey or None)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 1 if counts["failed"] else 0


def cmd_prepare_task(args) -> int:
    cfg = Config.load(args.config)
    task = slurm.read_task(Path(args.tasks), args.index)
    if this_job_cancelled(cfg.library_dir):
        # a late prepare would rewrite the folders a new submit owns and queue a second ORCA array
        print(f"{task['inchikey']}: this job was cancelled by `orcadesc cancel`, not prepared")
        return 0
    try:
        status = prepare_molecule(cfg, task["inchikey"], task["input_smiles"], force=args.force,
                                  rerun_completed=args.rerun_completed)
    except ParamsMismatch as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    return 0 if status == "prepared" else 1


def cmd_orca_task(args) -> int:
    cfg = Config.load(args.config)
    task = slurm.read_task(Path(args.tasks), args.index)
    if "conformers" in task:  # a packed element (slurm.orca_batch)
        statuses = run_orca_chunk(cfg, task["inchikey"], task["conformers"])
        return 0 if all(s in ("completed", CANCELLED_AT_START) for s in statuses.values()) else 1
    status = run_orca_conformer(cfg, task["inchikey"], task["conformer"])
    return 0 if status in ("completed", CANCELLED_AT_START) else 1


def cmd_gxtb_task(args) -> int:
    """The ``dft.engine: gxtb`` counterpart of ``orca-task``."""
    from desc_utils.submit.gxtb import run_gxtb_chunk
    cfg = Config.load(args.config)
    task = slurm.read_task(Path(args.tasks), args.index)
    # {"conformers": [...]} since dft.gxtb.batch_size; {"conformer": ...} in arrays queued before it
    conformers = task.get("conformers") or [task["conformer"]]
    statuses = run_gxtb_chunk(cfg, task["inchikey"], conformers)
    return 0 if all(s in ("completed", CANCELLED_AT_START) for s in statuses.values()) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m desc_utils.submit", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("submit", help="run bceg for the input list, then queue the ORCA stage")
    p.add_argument("config")
    p.add_argument("--dry-run", action="store_true", help="report what would be submitted; writes nothing")
    p.add_argument("--force", action="store_true", help="also resubmit molecules recorded complete or in progress")
    p.add_argument("--rerun-completed", action="store_true",
                   help="(g-xTB) run completed conformers again, overwriting their outputs, e.g. to add the molden "
                        "files of dft.gxtb.molden; conformers still in progress need --force as well")
    p.add_argument("--no-sbatch", action="store_true", help="write the job scripts but do not call sbatch")
    p.set_defaults(func=cmd_submit)

    p = sub.add_parser("cancel", help="scancel every job of the library; what was cut short becomes failed (reason: cancelled)")
    p.add_argument("config")
    p.add_argument("--dry-run", action="store_true", help="report what would be cancelled; cancels and writes nothing")
    p.set_defaults(func=cmd_cancel)

    p = sub.add_parser("fetch-weights", help="(login node) download the UMA weights into the Hugging Face cache")
    p.add_argument("--model", default="uma-s-1p2")
    p.set_defaults(func=cmd_fetch_weights)

    p = sub.add_parser("status", help="state of every molecule of the input list, from the records")
    p.add_argument("config")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("cost", help="core-hours and GPU-hours per molecule and stage, from the records")
    p.add_argument("config")
    p.add_argument("--csv", help="also write the table to this CSV (one row per molecule, joinable on inchikey)")
    p.set_defaults(func=cmd_cost)

    p = sub.add_parser("nbo-json", help="convert finished conformers' singlepoint.nbo to singlepoint_nbo.json "
                                        "(needs orca_2json: module load orca/6.1.0)")
    p.add_argument("target", help="library config (YAML) or library directory")
    p.add_argument("--lowest", action="store_true",
                   help="only the lowest single point energy conformer of each molecule (~4 MB per file)")
    p.add_argument("--inchikey", action="append", help="only this molecule (repeatable)")
    p.add_argument("--overwrite", action="store_true", help="convert again where singlepoint_nbo.json exists")
    p.add_argument("--dry-run", action="store_true", help="list what would be converted; writes nothing")
    p.add_argument("--orca-2json", help="path of orca_2json (default: the one on PATH)")
    p.set_defaults(func=cmd_nbo_json)

    p = sub.add_parser("prepare-task", help="(cluster) split one molecule's ensemble and submit its ORCA array")
    p.add_argument("config")
    p.add_argument("--tasks", required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--rerun-completed", action="store_true")
    p.set_defaults(func=cmd_prepare_task)

    p = sub.add_parser("orca-task", help="(cluster) run ORCA for one conformer and record the outcome")
    p.add_argument("config")
    p.add_argument("--tasks", required=True)
    p.add_argument("--index", type=int, required=True)
    p.set_defaults(func=cmd_orca_task)

    p = sub.add_parser("gxtb-task", help="(cluster) run g-xTB for one chunk of conformers and record the outcomes")
    p.add_argument("config")
    p.add_argument("--tasks", required=True)
    p.add_argument("--index", type=int, required=True)
    p.set_defaults(func=cmd_gxtb_task)

    args = parser.parse_args(argv)
    return args.func(args)
