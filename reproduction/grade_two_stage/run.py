"""Run the cloud GraDe-IF decoder under the released two-stage protocol."""

import argparse
from pathlib import Path
import sys

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from reproduction.plan1_formal.run import (
    DEVICE,
    PEER,
    blind_encode,
    calibrate,
    gpu,
    read,
    score,
)
from reproduction.two_stage.train import train
from ligandchorus.model import build_model
from ligandchorus.records import RecordStore, targeted_training_entries
from ligandchorus.sampling import regional_temperature
from ligandchorus.substitution_schedule import load_schedule, reverse_trajectory
from ligandchorus.validation import load_validation
from calibrate import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "calibrate", "score"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--split", type=Path, default=REPO / "reproduction/two_stage/split"
    )
    parser.add_argument("--blosum", type=Path, required=True)
    parser.add_argument("--grade-table", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    forward, products, transitions, grid = load_schedule(args.blosum, args.grade_table)
    forward, products, transitions = (
        x.float().to(DEVICE) for x in (forward, products, transitions)
    )

    def loss(model, enc, mask, native, valid, generator):
        stage = int(
            torch.randint(0, grid[-1] + 1, (), device=DEVICE, generator=generator)
        )
        noisy = torch.full_like(native, model.mask_token)
        noisy[valid] = torch.multinomial(
            forward[stage, native[valid]], 1, generator=generator
        ).flatten()
        clock = torch.full((native.shape[0],), stage / grid[-1], device=DEVICE)
        return model.compute_substitution_loss(
            {"mask": mask, "chain_mask": valid}, native, noisy, clock, encoded=enc
        )

    def draw_grade(model, features, encoded, mode, seed, inside, outside):
        mask = features["mask"].expand(10, -1)
        design = mask.bool() & features["chain_mask"].bool()
        enc = tuple(x.expand(10, *x.shape[1:]) for x in encoded)
        return reverse_trajectory(
            model,
            enc,
            mask,
            design,
            regional_temperature(features, inside, outside),
            torch.Generator(device=DEVICE).manual_seed(seed),
            products,
            transitions,
            grid,
            "argmax",
            True,
        )[-1]

    modes = ("grade",)
    if args.phase == "train":
        train(args, modes=modes, substitution=loss, sample_fn=draw_grade)
        return
    assets = read(PEER / "assets.json")
    files = assets["files"]

    def asset(key):
        path = Path(files[key]["path"])
        if digest(path) != files[key]["sha256"]:
            raise ValueError(f"Archived input changed: {key}")
        return path

    model = build_model(DEVICE).eval()
    model.ligandmpnn.load_state_dict(
        torch.load(asset("official_ligandmpnn"), weights_only=True, map_location="cpu")[
            "model_state_dict"
        ]
    )
    if args.phase == "score":
        score(args.out, model, args.smoke, modes=modes, sample_fn=draw_grade)
        return
    manifest = asset("training_manifest")
    entries, _ = targeted_training_entries(
        manifest, asset("enzyme_training_targets"), 5044
    )
    store = RecordStore(manifest, Path(assets["directories"]["training_shard_root"]))
    cases = load_validation(asset("validation_panel"), manifest, store, entries)
    assert len(cases) == 128
    if args.smoke:
        cases = cases[:2]
    validation = [
        (case, tuple(x.cpu() for x in blind_encode(model, gpu(case.features))))
        for case in cases
    ]
    calibrate(
        args.out,
        model,
        validation,
        assets,
        args.smoke,
        modes=modes,
        sample_fn=draw_grade,
    )


if __name__ == "__main__":
    main()
