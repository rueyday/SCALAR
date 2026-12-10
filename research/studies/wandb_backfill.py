#!/usr/bin/env python
"""Backfill TensorBoard runs into Weights & Biases.

Why not `wandb sync --sync-tensorboard`: it is deprecated, names runs randomly
(`genial-water-1`), and namespaces every scalar under the run-directory name
(`v47_rawgeo/train/total_loss`), so two arms never share a chart axis. This
logs common keys (`train/total_loss`) under the arm's real name instead, which
is the whole point of putting them side by side.

Run ids are deterministic (derived from the directory name), so re-running
UPDATES the same wandb run rather than creating a duplicate -- safe to re-run
periodically to pick up new epochs from a live training.

Usage:
    python research/studies/wandb_backfill.py                     # all arms
    python research/studies/wandb_backfill.py v47_rawgeo v41_graffenc
"""
import glob
import hashlib
import json
import os
import os.path as osp
import sys

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator, ScalarEvent)

OUTPUT = osp.join(osp.dirname(osp.abspath(__file__)), '..', '..', 'third_party',
                  'ScalePluckerNet', 'output')
# Runs live under output/<dataset>/<name>; the dataset dir is NOT fixed (this
# used to be hardcoded to synthetic_found8, which silently skipped every run
# trained on any other dataset -- e.g. v69_sound on synthetic_sound1).
ROOT = osp.join(OUTPUT, 'synthetic_found8')          # back-compat default


def resolve_run(name):
    """Absolute path of run `name` under any output/<dataset>/ directory."""
    if osp.isdir(name):
        return name
    hits = sorted(glob.glob(osp.join(OUTPUT, '*', name)))
    if not hits:
        return osp.join(ROOT, name)                  # preserve old error path
    if len(hits) > 1:
        print('  %-16s ambiguous, using %s' % (name, hits[-1]))
    return hits[-1]
PROJECT = os.environ.get('WANDB_PROJECT', 'scalepluckernet')


def run_id(name, run_dir=None):
    """wandb run id for `name`.

    Deterministic md5 by default, so re-running UPDATES the same run. But a
    DELETED run id can NEVER be reused (wandb: "was previously created and
    deleted"), which permanently breaks the md5 mapping -- so a `.wandb_id`
    file in the run directory overrides it. Write a fresh id there if a run
    was ever deleted. Do not delete runs to "clean up" duplicate points.
    """
    if run_dir:
        f = osp.join(run_dir, '.wandb_id')
        if osp.exists(f):
            return open(f).read().strip()
    return hashlib.md5(name.encode()).hexdigest()[:8]


def read_scalars(run_dir):
    """{tag: {step: value}} across ALL event files, last write wins.

    Last-wins is what makes a resumed run correct: v41 restarted from epoch 0
    and re-logged steps the first event file already had, so the later file's
    values are the ones that belong to the run being described.
    """
    out = {}
    files = sorted(glob.glob(osp.join(run_dir, 'events.out.tfevents.*')),
                   key=osp.getmtime)
    for f in files:
        acc = EventAccumulator(f, size_guidance={'scalars': 0})
        acc.Reload()
        for tag in acc.Tags()['scalars']:
            d = out.setdefault(tag, {})
            for ev in acc.Scalars(tag):
                d[ev.step] = ev.value
    return out, len(files)


def steps_per_epoch(scalars):
    """Recover the epoch length in iterations.

    trainer.py logs train scalars at `start_iter + curr_iter` where
    `start_iter = (epoch - 1) * n_steps`, so epoch 0 lands at exactly -n_steps.
    That makes the most negative train step an EXACT read of the epoch length,
    rather than a ratio estimate biased by where the run happened to stop.
    """
    tr = [s for t, d in scalars.items() if t.startswith('train/') for s in d]
    if tr and min(tr) < 0:
        return -min(tr)
    va = [s for t, d in scalars.items() if t.startswith('val/') for s in d]
    if tr and va and max(va) > 0:            # fallback: round the ratio
        return int(round(max(tr) / max(va) / 100.0)) * 100
    return 1000


def backfill(name):
    import wandb
    run_dir = resolve_run(name)
    scalars, n_files = read_scalars(run_dir)
    if not scalars:
        print('  %-16s no scalars found, skipped' % name)
        return

    cfg = {}
    cfg_path = osp.join(run_dir, 'config.json')
    if osp.exists(cfg_path):
        try:
            cfg = json.load(open(cfg_path))
        except Exception as e:
            print('  %-16s config.json unreadable (%s)' % (name, e))

    spe = steps_per_epoch(scalars)

    # Train is logged per ITERATION, val per EPOCH. wandb has ONE global step
    # counter, so logging both against it would stack every val point at the
    # far left. Put both on a shared `epoch` axis instead -- which also makes
    # arms comparable to each other at equal epochs.
    rows = {}
    for tag, d in scalars.items():
        for step, val in d.items():
            ep = step / float(spe) + 1.0 if tag.startswith('train/') else float(step)
            rows.setdefault(round(ep, 6), {})[tag] = val

    rid = run_id(name, run_dir)
    run = wandb.init(project=PROJECT, name=name, id=rid, resume='allow',
                     config=dict(cfg, steps_per_epoch=spe), reinit=True)
    wandb.define_metric('epoch')
    wandb.define_metric('train/*', step_metric='epoch')
    wandb.define_metric('val/*', step_metric='epoch')

    for ep in sorted(rows):
        wandb.log(dict(rows[ep], epoch=ep))
    run.finish()
    print('  %-16s %d tags, %d pts, %d file(s), %d steps/epoch, %.1f epochs -> %s'
          % (name, len(scalars), len(rows), n_files, spe, max(rows), rid))


if __name__ == '__main__':
    names = sys.argv[1:] or sorted(
        d for d in os.listdir(ROOT) if osp.isdir(osp.join(ROOT, d)))
    print('backfilling %d run(s) into project %r' % (len(names), PROJECT))
    for n in names:
        backfill(n)
