'''Main entry point for running open-ended training algorithms.'''
import hydra
from omegaconf import OmegaConf

from evaluation.heldout_eval import run_heldout_evaluation, log_heldout_metrics
from evaluation.n_agent_heldout_eval import run_n_agent_heldout_evaluation
from common.plot_utils import get_metric_names
from common.wandb_visualizations import Logger
from open_ended_training.rotate_without_pop import run_rotate_without_pop
from open_ended_training.rotate_with_mixed_play import run_rotate_with_mixed_play
from open_ended_training.rotate import run_rotate
from open_ended_training.cole import run_cole
from open_ended_minimax import run_minimax
from paired import run_paired

@hydra.main(version_base=None, config_path="configs", config_name="base_config_oel")
def run_training(cfg):
    print(OmegaConf.to_yaml(cfg, resolve=True))
    wandb_logger = Logger(cfg)

    if cfg.algorithm["ALG"] == "rotate":
        ego_policy, final_ego_params, init_ego_params = run_rotate(cfg, wandb_logger)
    elif cfg.algorithm["ALG"] == "rotate_without_pop":
        ego_policy, final_ego_params, init_ego_params = run_rotate_without_pop(cfg, wandb_logger)
    elif cfg.algorithm["ALG"] == "rotate_with_mixed_play":
        ego_policy, final_ego_params, init_ego_params = run_rotate_with_mixed_play(cfg, wandb_logger)
    elif cfg.algorithm["ALG"] == "cole":
        ego_policy, final_ego_params, init_ego_params = run_cole(cfg, wandb_logger)
    elif cfg.algorithm["ALG"] == "open_ended_minimax":
        ego_policy, final_ego_params, init_ego_params = run_minimax(cfg, wandb_logger)
    elif cfg.algorithm["ALG"] == "paired":
        ego_policy, final_ego_params, init_ego_params = run_paired(cfg, wandb_logger)
    else:
        raise NotImplementedError("Selected method not implemented.")

    if cfg["run_heldout_eval"]:
        metric_names = get_metric_names(cfg["task"]["ENV_NAME"])
        ego_as_2d = False if cfg.algorithm["ALG"] in ["cole", "paired"] else True
        # Dispatch to N-agent eval path when EGO_INDICES is explicitly configured or algorithm natively assumes it
        if "EGO_INDICES" in cfg["task"] or cfg.algorithm["ALG"] in ["rotate", "rotate_without_pop"]:
            eval_metrics, ego_names, heldout_names = run_n_agent_heldout_evaluation(
                cfg, ego_policy, final_ego_params, init_ego_params, ego_as_2d=ego_as_2d
            )
        else:
            eval_metrics, ego_names, heldout_names = run_heldout_evaluation(
                cfg, ego_policy, final_ego_params, init_ego_params, ego_as_2d=ego_as_2d
            )
        log_heldout_metrics(
            cfg, wandb_logger, eval_metrics, ego_names, heldout_names, metric_names, ego_as_2d=ego_as_2d
        )

    wandb_logger.close()

if __name__ == '__main__':
    run_training()