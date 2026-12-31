# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import importlib

VERL_PATH = os.getenv("VERL_PATH")
ENV = {
    "mlnx": {
        "NCCL_IB_HCA": "mlx5_2:1,mlx5_3:1,mlx5_4:1,mlx5_5:1,mlx5_6:1,mlx5_7:1,mlx5_8:1,mlx5_9:1",
        "ROCSHMEM_MAX_NUM_CONTEXTS": "48",
        "ROCSHMEM_HEAP_SIZE": "2684354560",
        "ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX": "288",
        "ROCSHMEM_TOPO_FILE_FORCE": f"{VERL_PATH}/examples/topo/topo.config",
        "ROCSHMEM_ALLOWED_IBV_DEVICES": "mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9",
    },
    "shca": {
        "NCCL_PXN_DISABLE": "0",
        "NCCL_PLUGIN_P2P": "ib",
        "NCCL_NET_PLUGIN": "shca",
        "NCCL_SOCKET_IFNAME": "ib0",
        "NCCL_IB_HCA": "shca_0:1,shca_1:1,shca_2:1,shca_3:1",
        "RCCL_PXN_GPU_BALANCE": "1",
        "RCCL_NET_PLANE": "shca_0,shca_3|shca_1,shca_2",
        "SHCA_DEBUG_MASK": "0",
        "SHCA_CMR_LOG_LEVEL": "1",
        "UCX_IB_NUM_PATHS": "1",
    },
}


class Hcu:
    """FSDP-only Hygon settings from verl-das 580141f9, independent of Megatron."""

    def hooks(self):
        os.environ.setdefault("SGLANG_USE_AITER", "0")
        return {
            "trainer.constants_ppo": self.runtime,
            "utils.flops_counter": self.flops,
            "utils.vllm.rocm_vllm_moe_expert_map": self.experts,
        }

    @staticmethod
    def runtime(module):
        env = module.PPO_RAY_RUNTIME_ENV["env_vars"]
        env.pop("NCCL_DEBUG", None)
        env.update(
            VLLM_LOGGING_LEVEL="ERROR",
            TORCH_CPP_LOG_LEVEL="fatal",
            GLOG_minloglevel="3",
            GPU_MAX_HW_QUEUES="10",
        )
        network = os.getenv("NET_TYPE")
        if network is not None:
            env.update(ENV[network])

    @staticmethod
    def flops(module):
        module._DEVICE_FLOPS.update(BW1000=480e12, BW1100=360e12, BW1101=360e12)

    @staticmethod
    def experts(module):
        try:
            moe = importlib.import_module("vllm.model_executor.layers.fused_moe")
            manager = importlib.import_module(
                "vllm.model_executor.layers.fused_moe.expert_map_manager"
            )
            if hasattr(moe, "RoutedExperts") and hasattr(
                manager, "determine_expert_map"
            ):
                return
        except ImportError:
            pass
        module.restore_moe_expert_maps = lambda model: 0
