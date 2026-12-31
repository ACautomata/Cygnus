"""Install worker-specific extensions only when verl imports the corresponding backend."""

import importlib
import os
from functools import wraps

import torch
from wrapt import register_post_import_hook

from cygnus.adapters.dual_segment_training import DualSegmentAgentLoopWorker
from cygnus.adapters.rollout_correction import ImportanceWeightDistribution
from cygnus.adapters.segment_actor import SegmentLossTrace
from cygnus.adapters.verl_config import SegmentExpandedBatchValidation
from cygnus.verl.hcu import Hcu

SEGMENT_LOSS_TRACE = SegmentLossTrace()


class CygnusPlugin:
    def install(self, version):
        if version != "0.9.0":
            raise RuntimeError(f"Cygnus requires verl 0.9.0, found {version}")
        hooks = {
            "workers.config.optimizer": self.optimizer,
            "workers.engine.fsdp.transformer_impl": self.engine,
            "workers.rollout.vllm_rollout.vllm_async_server": self.server,
            "experimental.agent_loop.single_turn_agent_loop": self.single_turn,
            "trainer.ppo.rollout_corr_helper": self.correction,
        }
        if torch.version.hip is not None:
            hooks.update(Hcu().hooks())
        if self.prompt_rows(1) == 2:
            hooks.update(
                {
                    "workers.config.actor": self.actor,
                    "workers.utils.losses": self.losses,
                    "trainer.ppo.v1.agent_loop_tq": self.worker,
                    "trainer.ppo.v1.trainer_base": self.trainer,
                }
            )
        for name, callback in hooks.items():
            register_post_import_hook(callback, "verl." + name)

    @staticmethod
    def prompt_rows(size):
        return SegmentExpandedBatchValidation().prompt_rows(
            train_batch_size=size,
            scoring_arm=os.getenv("CYGNUS_SCORING_ARM", ""),
            segment_loss_mode=os.getenv("CYGNUS_SEGMENT_LOSS_MODE", ""),
        )

    @staticmethod
    def optimizer(module):
        original = module.FSDPOptimizerConfig.__post_init__

        @wraps(original)
        def initialize(config):
            if config.lr_scheduler_type == "linear" and config.warmup_style is None:
                return module.OptimizerConfig.__post_init__(config)
            return original(config)

        module.FSDPOptimizerConfig.__post_init__ = initialize

    def engine(self, module):
        engine = module.FSDPEngine
        original = engine._build_lr_scheduler

        @wraps(original)
        def scheduler(instance, optimizer):
            config = instance.optimizer_config
            if config.lr_scheduler_type != "linear":
                return original(instance, optimizer)
            total = config.total_training_steps
            warmup = config.lr_warmup_steps
            if warmup <= 0:
                warmup = int(config.lr_warmup_steps_ratio * total)
            if total < warmup:
                raise ValueError("linear warmup exceeds training steps")

            def scale(step):
                if not config.zero_indexed_step:
                    step += 1
                if step < warmup:
                    return step / warmup
                return max(0.0, (total - step) / max(1, total - warmup))

            return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)

        engine._build_lr_scheduler = scheduler
        if self.prompt_rows(1) == 2:
            extension = importlib.import_module("cygnus.verl.engine")
            engine.forward_backward_batch = (
                extension.SegmentEngine.forward_backward_batch
            )

    @staticmethod
    def server(module):
        # The server maps both stop and length to completed. Carry the original
        # reason in the per-request extra fields before that information is lost.
        extract = module.extract_prompt_logprobs
        generate = module.vLLMHttpServer.generate

        @wraps(extract)
        def capture(output, num_prompt_logprobs, result_dict):
            if output.outputs[0].finish_reason == "length":
                result_dict["truncated"] = True
            return extract(output, num_prompt_logprobs, result_dict)

        @wraps(generate)
        async def generate_tokens(*args, **kwargs):
            result = await generate(*args, **kwargs)
            if result.extra_fields.get("truncated"):
                result.stop_reason = "length"
            return result

        module.extract_prompt_logprobs = capture
        module.vLLMHttpServer.generate = generate_tokens

    @staticmethod
    def single_turn(module):
        run = module.SingleTurnAgentLoop.run

        @wraps(run)
        async def masked(loop, *args, **kwargs):
            result = await run(loop, *args, **kwargs)
            continuous = loop.enable_continuous_token and not result.multi_modal_data
            if result.extra_fields.get("truncated") and not continuous:
                result.response_mask = [0] * len(result.response_mask)
            return result

        module.SingleTurnAgentLoop.run = masked

    @staticmethod
    def correction(module):
        compute = module.compute_is_metrics

        @wraps(compute)
        def metrics(
            rollout_is_weights,
            raw_rollout_is_weights,
            log_ratio_for_metrics,
            response_mask,
            rollout_is,
            *args,
            **kwargs,
        ):
            result = compute(
                rollout_is_weights,
                raw_rollout_is_weights,
                log_ratio_for_metrics,
                response_mask,
                rollout_is,
                *args,
                **kwargs,
            )
            if rollout_is == "token":
                weights = rollout_is_weights.masked_select(response_mask.bool())
                result.update(
                    ImportanceWeightDistribution().summarize(
                        weights.detach().cpu().tolist()
                    )
                )
            return result

        module.compute_is_metrics = metrics

    def actor(self, module):
        validate = module.ActorConfig.validate

        @wraps(validate)
        def expanded(config, n_gpus, train_batch_size, model_config=None):
            return validate(
                config, n_gpus, self.prompt_rows(train_batch_size), model_config
            )

        module.ActorConfig.validate = expanded

    @staticmethod
    def losses(module):
        module.ppo_loss = (
            importlib.import_module("cygnus.verl.loss").SegmentPolicy().ppo_loss
        )

    @staticmethod
    def worker(module):
        # Ray has already decorated the class. Keep its constructor, manager
        # and task settlement, replacing only the worker's internal callback.
        worker = module.AgentLoopWorkerTQ.__ray_metadata__.modified_class

        async def postprocess(self, output, validate, **kwargs):
            if not output:
                return
            if isinstance(output, list):
                raise ValueError("ST requires one dual-segment output per rollout")
            return await DualSegmentAgentLoopWorker.from_verl(self).postprocess(
                output, kwargs, validate
            )

        worker._agent_loop_postprocess = postprocess

    @staticmethod
    def trainer(module):
        extension = importlib.import_module("cygnus.verl.trainer").SegmentTrainer
        trainer = module.PPOTrainer
        update = trainer._update_actor

        @wraps(update)
        def update_actor(self, batch, metrics):
            batch.extra_info["global_steps"] = self.global_steps
            extension._record_st_actor_batch_material(self, batch)
            return update(self, batch, metrics)

        trainer._compute_advantage = extension._compute_advantage
        trainer._update_actor = update_actor
