import argparse
import copy
from pathlib import Path
from types import SimpleNamespace

import yaml

from trainers.utils import set_seed


def load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_base_args(cfg):
    project = cfg["project"]
    data = cfg["data"]
    loss_d = cfg["loss"]["degradation"]
    loss_e = cfg["loss"]["enhancement"]
    loss_exp = cfg["loss"]["exposure"]
    loss_m = cfg["loss"]["mutual"]
    save = cfg["save"]
    weights = cfg.get("weights", {})

    args = SimpleNamespace()

    # Project settings.
    args.seed = project.get("seed", 3407)
    args.gpu = project.get("gpu", 0)
    args.amp = project.get("amp", False)
    args.deterministic = project.get("deterministic", True)

    # Dataset and loader settings.
    args.normal_dir = data["normal_dir"]
    args.low_dir = data["low_dir"]
    args.pseudo_low_dir = data["pseudo_low_dir"]
    args.pseudo_gt_dir = data["pseudo_gt_dir"]
    args.img_size = data.get("img_size", 256)
    args.batch_size = data.get("batch_size", 8)
    args.num_workers = data.get("num_workers", 2)

    # Checkpoint paths.
    args.d_weight = weights.get("d_weight", "")
    args.e_weight = weights.get("e_weight", "")
    args.resume = weights.get("resume", "")

    # Degradation loss weights.
    args.lambda_d_adv = loss_d.get("lambda_d_adv", 0.5)
    args.lambda_lum = loss_d.get("lambda_lum", 2.0)
    args.lambda_struct_hf = loss_d.get("lambda_struct_hf", 0.2)
    args.lambda_black = loss_d.get("lambda_black", 2.0)
    args.lambda_chroma = loss_d.get("lambda_chroma", 0.05)
    args.lambda_tv = loss_d.get("lambda_tv", 0.01)

    # Enhancement loss weights.
    args.lambda_e_recon = loss_e.get("lambda_e_recon", 1.0)
    args.lambda_e_hf = loss_e.get("lambda_e_hf", 0.5)
    args.lambda_e_s1 = loss_e.get("lambda_e_s1", 0.05)
    args.lambda_e_exp = loss_e.get("lambda_e_exp", 0.2)

    # Exposure regularization settings.
    args.exp_bright_thr = loss_exp.get("exp_bright_thr", 0.70)
    args.exp_white_thr = loss_exp.get("exp_white_thr", 0.92)
    args.exp_max_gain = loss_exp.get("exp_max_gain", 2.5)
    args.exp_max_delta = loss_exp.get("exp_max_delta", 0.25)

    # Mutual optimization loss weights.
    args.lambda_feedback = loss_m.get("lambda_feedback", 5.0)
    args.lambda_d_hf = loss_m.get("lambda_d_hf", 0.5)

    # Output intervals.
    args.sample_every = save.get("sample_every", 1)
    args.save_every = save.get("save_every", 10)

    return args


def run_pipeline(cfg):
    # Import training stages lazily so configuration/help commands do not require
    # the full torchvision training stack to be initialized.
    from trainers.wdg_pretraining import pretrain_wdg
    from trainers.swen_pretraining import pretrain_swen
    from trainers.dynamic_mutual_learning import train_dynamic_mutual_learning
    from trainers.static_pseudo_pair_generation import generate_static_pseudo_pairs

    project = cfg["project"]
    stages = cfg["stages"]
    epochs = cfg["epochs"]
    optim = cfg["optim"]

    work_dir = Path(project["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    base_args = make_base_args(cfg)
    set_seed(base_args.seed, deterministic=base_args.deterministic)

    stage1_dir = work_dir / "stage1_D"
    stage3_dir = work_dir / "stage3_E"
    stage4_dir = work_dir / "stage4_mutual"

    run_wdg_pretraining = stages.get("train_degradation", True)
    run_swen_pretraining = stages.get("train_enhancement", True)
    wdg_best = str(stage1_dir / "weights" / "best.pth")
    swen_best = str(stage3_dir / "weights" / "best.pth")
    if not run_wdg_pretraining and base_args.d_weight:
        wdg_best = base_args.d_weight
    if not run_swen_pretraining and base_args.e_weight:
        swen_best = base_args.e_weight

    # Stage 1: train the degradation branch.
    if run_wdg_pretraining:
        args = copy.deepcopy(base_args)
        args.epochs = epochs.get("degradation", 80)
        args.lr_dg = optim.get("lr_d_stage1", 2e-5)
        args.lr_disc = optim.get("lr_disc_stage1", 1e-5)
        args.save_dir = str(stage1_dir)

        print("\n========== Stage 1: WDG Pretraining ==========")
        pretrain_wdg(args)

    # Stage 2: generate static pseudo pairs.
    if stages.get("generate_pairs", True):
        args = copy.deepcopy(base_args)
        args.save_dir = str(work_dir / "stage2_generate")
        args.d_weight = wdg_best

        print("\n========== Stage 2: Static Pseudo-Paired Data Generation ==========")
        generate_static_pseudo_pairs(args)

    # Stage 3: train the enhancement branch.
    if run_swen_pretraining:
        args = copy.deepcopy(base_args)
        args.epochs = epochs.get("enhancement", 80)
        args.lr_e = optim.get("lr_e_stage3", 5e-5)
        args.save_dir = str(stage3_dir)

        print("\n========== Stage 3: S-WEN Pretraining ==========")
        pretrain_swen(args)

    # Stage 4: run dynamic mutual optimization.
    if stages.get("train_mutual", True):
        args = copy.deepcopy(base_args)
        args.epochs = epochs.get("mutual", 500)
        args.freeze_e_epochs = epochs.get("freeze_e_epochs", 20)
        args.lr_dg = optim.get("lr_d_mutual", 1e-5)
        args.lr_e = optim.get("lr_e_mutual", 2e-5)
        args.lr_disc = optim.get("lr_disc_mutual", 5e-6)
        args.d_weight = wdg_best
        args.e_weight = swen_best
        args.save_dir = str(stage4_dir)

        print("\n========== Stage 4: Dynamic Mutual Learning ==========")
        train_dynamic_mutual_learning(args)

    print("\nAll selected stages finished.")
    print(f"Work dir: {work_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--opt",
        type=str,
        required=True,
        help="Path to training yaml config."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.opt)
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
