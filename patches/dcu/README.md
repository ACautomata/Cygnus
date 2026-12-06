# DCU patches for the pinned verl-das base

`0001-hcu-init.patch` is the vendor-documented HCU entry point: it replaces
`third_party/verl/verl/__init__.py` with `hcu_verl/patch_init.py` (import
`torch` and load `hcu_verl.verl_adaptor` when `torch.version.hip` is set).
It applies inside `third_party/verl`.

`0002-hcu-adaptor-optional-megatron.patch` guards the adaptor's Megatron
checkpoint patch. The stock image has no transformer_engine build for torch
2.10, so importing `megatron.core` fails. The guarded path is not used by the
FSDP2 GRPO run. It applies inside the verl-das root.

`0003-vllm-moe-expert-map-guard.patch` guards the ROCm expert-map restore that
verl calls on every weight refit. It imports `RoutedExperts`, which exists only
in vLLM >= 0.25; the newest public DCU wheel is 0.21.0. Dense models (the T3
model is Qwen2.5-0.5B) have no routing buffers, so returning early is correct.
It applies inside `third_party/verl`.

All patches are applied by `scripts/apply_dcu_patches.sh`, which also verifies
that the base tree contains no other tracked modifications.
