import argparse
import pprint
import yaml


def parse_options():
    parser = argparse.ArgumentParser(description="diffusion fine-tuning")

    global_group = parser.add_argument_group("global")
    global_group.add_argument("--config", type=str, default="config.yaml")
    global_group.add_argument("--pretrained_model_name_or_path", type=str, required=False)
    global_group.add_argument("--output_dir", type=str, default="../checkpoints")
    global_group.add_argument("--exp_name", type=str, default="")
    global_group.add_argument("--seed", type=int, default=2434)

    dataset_group = parser.add_argument_group("dataset")
    dataset_group.add_argument("--train_data_dir", type=str, required=False)
    dataset_group.add_argument("--dataloader_num_workers", type=int, default=0)
    dataset_group.add_argument("--resolution", type=int, default=512)
    dataset_group.add_argument("--gt_modal_ratio", type=float, default=0.75)
    dataset_group.add_argument("--mask_threshold", type=float, default=0.5)

    training_group = parser.add_argument_group("training")
    training_group.add_argument("--train_batch_size", type=int, default=4)
    training_group.add_argument("--num_train_epochs", type=int, default=100)
    training_group.add_argument("--max_train_steps", type=int, default=None)
    training_group.add_argument("--checkpointing_steps", type=int, default=500)
    training_group.add_argument("--checkpoints_total_limit", type=int, default=None)
    training_group.add_argument("--resume_from_checkpoint", type=str, default=None)
    training_group.add_argument("--gradient_accumulation_steps", type=int, default=1)
    training_group.add_argument("--gradient_checkpointing", action="store_true")

    network_group = parser.add_argument_group("network")
    network_group.add_argument("--drop_prob", type=float, default=0.1)
    network_group.add_argument("--conditioning_scale", type=float, default=1.0)
    network_group.add_argument("--conditioning_channels", type=int, default=2)
    network_group.add_argument("--guidance_scale", type=float, default=2.0)
    network_group.add_argument("--use_image_clip", action="store_true", default=False)

    optimizer_group = parser.add_argument_group("optimizer")
    optimizer_group.add_argument("--lr", type=float, default=5e-6)
    optimizer_group.add_argument("--lr_controlnet", type=float, default=5e-5)
    optimizer_group.add_argument("--scale_lr", action="store_true")
    optimizer_group.add_argument("--lr_scheduler", type=str, default="constant",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"])
    optimizer_group.add_argument("--lr_warmup_steps", type=int, default=500)
    optimizer_group.add_argument("--lr_num_cycles", type=int, default=1)
    optimizer_group.add_argument("--lr_power", type=float, default=1.0)
    optimizer_group.add_argument("--adam_beta1", type=float, default=0.9)
    optimizer_group.add_argument("--adam_beta2", type=float, default=0.999)
    optimizer_group.add_argument("--adam_weight_decay", type=float, default=1e-5)
    optimizer_group.add_argument("--adam_epsilon", type=float, default=1e-8)
    optimizer_group.add_argument("--max_grad_norm", type=float, default=1.0)

    misc_group = parser.add_argument_group("misc")
    misc_group.add_argument("--report_to", type=str, default="wandb")
    misc_group.add_argument("--enable_xformers_memory_efficient_attention", action="store_true")

    return parser


def parse_yaml_config(config_path, parser):
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    if not isinstance(config, dict):
        raise ValueError("The YAML root must be a mapping.")

    valid_fields = {
        action.dest
        for group in parser._action_groups
        for action in group._group_actions
        if action.dest != "help"
    }

    defaults = {}
    for section, values in config.items():
        if not isinstance(values, dict):
            raise ValueError(f"YAML section '{section}' must be a mapping.")
        for field, value in values.items():
            if field not in valid_fields:
                raise ValueError(
                    f"'{field}' is not a valid option in YAML section '{section}'."
                )
            defaults[field] = value

    parser.set_defaults(**defaults)


def argparse_to_str(parser, args=None):
    if args is None:
        preliminary, _ = parser.parse_known_args()
        if preliminary.config:
            parse_yaml_config(preliminary.config, parser)
        args = parser.parse_args()

    grouped = {}
    for group in parser._action_groups:
        values = {
            action.dest: getattr(args, action.dest, None)
            for action in group._group_actions
            if action.dest != "help"
        }
        if values:
            grouped[group.title] = values

    return args, f"```{pprint.pformat(grouped, indent=2)}```"


__all__ = ["parse_options", "parse_yaml_config", "argparse_to_str"]
