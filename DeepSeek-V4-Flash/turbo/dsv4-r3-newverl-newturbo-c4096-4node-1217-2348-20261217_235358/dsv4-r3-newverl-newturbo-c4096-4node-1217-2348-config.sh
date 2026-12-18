#!/usr/bin/env bash

set -xeuo pipefail
# Detached docker exec does not inherit the interactive CANN environment.
# Pin this launch to the installed toolkit used by torch_npu in this container.
CANN_DIR=/usr/local/Ascend
source $CANN_DIR/ascend-toolkit/set_env.sh
set +u
source $CANN_DIR/nnal/atb/set_env.sh --cxx_abi=1
set -u

CUSTOM_TRANSFORMER_OP_API_LIB="${ASCEND_HOME_PATH}/python/site-packages/cann_ops_transformer"
if [[ ! -d "${CUSTOM_TRANSFORMER_OP_API_LIB}" ]]; then
    echo "ERROR: cann_ops_transformer custom operator library was not found at ${CUSTOM_TRANSFORMER_OP_API_LIB}." >&2
    exit 1
fi
export LD_LIBRARY_PATH="${CUSTOM_TRANSFORMER_OP_API_LIB}:${LD_LIBRARY_PATH:-}"

########################### user-adjustable ###########################
# DEVICE is auto-detected by probing torch_npu; override only for special cases.
# if [[ -z "${DEVICE:-}" ]]; then
#     if python3 -c 'import torch_npu' >/dev/null 2>&1; then
#         DEVICE=npu
#     else
#         DEVICE=gpu
#     fi
# fi
DEVICE=npu
# if ! getent passwd "$(id -u)" >/dev/null 2>&1; then
#     echo "ma-user:x:$(id -u):$(id -g)::/tmp:/bin/bash" >> /etc/passwd 2>/dev/null || true
# fi
# export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}"
# export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}"
# python3 -c "import torch_npu; print(torch_npu.npu.is_available())"
INFER_BACKEND=${INFER_BACKEND:-vllm}
PROJECT_NAME=${PROJECT_NAME:-GRPO-DeepSeekV4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-dsv4-r3-newverl-newturbo-c4096-4node-1217-2348}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-}
NNODES=${NNODES:-4}

# Keep only the first NUM_HIDDEN_LAYERS blocks of the real weights for a smoke run.
NUM_HIDDEN_LAYERS=${NUM_HIDDEN_LAYERS:-4}


RAY_DATA_HOME="/efs_rl/z00886395"
# MODEL_PATH="/efs_rl/l50062496/ex/DeepSeek-V4-Flash"
MODEL_PATH="/efs_rl/z00886395/models/DeepSeek-V4-Flash-BF16"
CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${PROJECT_NAME}/${EXPERIMENT_NAME}"}
TRAIN_FILE="/efs_rl/z00886395_2/datasets/dapo-math-17k.parquet"
TEST_FILE="/efs_rl/z00886395/datasets/aime-2024.parquet"

# export VLLM_VERSION=0.23.0
export HYDRA_FULL_ERROR=1
export TRANSFORMERS_VERBOSITY=error

# export DSV4_DSA_SHAPE_DEBUG=1
# export VERL_DSV4_MOE_DEBUG=1
export ASCEND_GLOBAL_LOG_LEVEL=2
export FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA=${FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA:-1}
export FSDP_TURBO_CMP_MASK_MODE_WITHOUT_KV=${FSDP_TURBO_CMP_MASK_MODE_WITHOUT_KV:-3}
export LD_PRELOAD="/efs_rl/z00886395_2/jemalloc/jemalloc-5.3.0/lib/libjemalloc.so.2"

# Repository paths are inherited from the Ray node startup script.
: "${VERL_DIR:?Set VERL_DIR in the Ray startup script}"
: "${FSDP_TURBO_REPO:?Set FSDP_TURBO_REPO in the Ray startup script}"
: "${PYTHONPATH:?Set PYTHONPATH before ray start on every node}"

if [[ ! -f "${VERL_DIR}/verl/trainer/runtime_env.yaml" ]]; then
    echo "ERROR: VERL workspace was not found under ${VERL_DIR}." >&2
    exit 1
fi
WORKING_DIR=${WORKING_DIR:-"${VERL_DIR}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}
DSV4_ROTARY_PATCH_APPLIED=0

########################### end user-adjustable ###########################

########################### derived defaults ###########################
n_devices_per_node=${NDEVICES_PER_NODE:-16}
fsdp_size=${FSDP_SIZE:-32}
ep_dispatcher=eager

max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 20))
max_model_len=$((max_prompt_length + max_response_length))
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-4096}
gen_tp=${GEN_TP:-4}
gen_dp=${GEN_DP:-8}
gen_ep=${GEN_EP:-32}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.70}
# The 20k configuration uses a larger weight-sync bucket and rollout batch.
UPDATE_WEIGHTS_BUCKET_MB=${UPDATE_WEIGHTS_BUCKET_MB:-4096}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-128}
SP_SIZE=${SP_SIZE:-1}
KV_CP_SIZE=${KV_CP_SIZE:-4}
EP_SIZE=${EP_SIZE:-64}
TP_SIZE=${TP_SIZE:-1}
EXPERT_FSDP_SIZE=${EXPERT_FSDP_SIZE:-1}
case "${DEVICE}" in
    gpu)
        ;;
    npu)
        # Respect the outer launcher's per-node socket allocation. Defaults
        # keep this entry runnable by itself.
        export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
        export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-52000-59999}
        export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-65000}
        export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
        ep_dispatcher=all2all
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac

########################### shared turbo config values ###########################
ACTOR_TURBO="actor_rollout_ref.actor.fsdp_config.turbo_config"
REF_TURBO="actor_rollout_ref.ref.fsdp_config.turbo_config"

# DeepSeekV4 is a pure-text model: no model.visual.* blocks.
FSDP_APPLY_MODULES='{model.embed_tokens:{},'\
'model.layers.\{*\}:{},'\
'lm_head:{}}'

HOOK_MODULES="['model.layers.{*}']"
EXPERT_APPLY_MODULES="['model.layers.{*}.mlp.experts']"
RECOMPUTE_PLAN="['model.layers.{*}']"
ULYSSES_FUNCTION_PATCHES="[]"

# Context-parallel function patches are disabled in the first cut (CP size = 1).
# ULYSSES_FUNCTION_PATCHES="[{target_functions:['transformers.models.deepseek_v4.modeling_deepseek_v4.eager_attention_forward'],"\
# "type:full_attention},"\
# "{target_functions:['transformers.loss.loss_utils.ForCausalLMLoss'],"\
# "type:causal_lm_loss}]"
MODULE_PATCHES="[]"
ULYSSES_FUNCTION_PATCHES="[]"
# DeepSeekV4 native operators swapped for FSDPTurbo fused implementations.
# MODULE_PATCHES="[{target:transformers.models.deepseek_v4.modeling_deepseek_v4.DeepseekV4RMSNorm,"\
# "replacement:examples.deepseekv4.modeling_deepseek_v4.FSDPTurboDeepSeekV4RMSNorm},"\
# "{target:transformers.models.deepseek_v4.modeling_deepseek_v4.DeepseekV4HyperConnection,"\
# "replacement:examples.deepseekv4.modeling_deepseek_v4.FSDPTurboDeepSeekV4HyperConnection},"\
# "{target:transformers.models.deepseek_v4.modeling_deepseek_v4.DeepseekV4HCACompressor.forward,"\
# "replacement:fsdp_turbo.models.deepseek.deepseek_v4.modeling.DeepseekV4HCACompressor.forward},"\
# "{target:transformers.models.deepseek_v4.modeling_deepseek_v4.DeepseekV4CSACompressor.forward,"\
# "replacement:fsdp_turbo.models.deepseek.deepseek_v4.modeling.DeepseekV4CSACompressor.forward},"\
# "{target:transformers.models.deepseek_v4.modeling_deepseek_v4.DeepseekV4Attention.forward,"\
# "replacement:fsdp_turbo.models.deepseek.deepseek_v4.modeling.DeepseekV4Attention.forward}]"

########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=128
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=False
    data.filter_overlong_prompts_workers=0
    data.truncation='left'
    data.shuffle=True
    # ++data.apply_chat_template_kwargs.enable_thinking=True
)

MODEL=(
    actor_rollout_ref.model.use_fused_kernels=False
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    # Load the real DeepSeek-V4-Flash weights but keep only the first
    # NUM_HIDDEN_LAYERS transformer blocks (smoke-run down-size).
    # +actor_rollout_ref.model.ignore_mismatched_sizes=True
    +actor_rollout_ref.model.override_config.attn_implementation=eager
    +actor_rollout_ref.model.override_config.use_sparse_flash_attn=True
    +actor_rollout_ref.model.override_config._experts_implementation=eager
    +actor_rollout_ref.model.override_config.num_nextn_predict_layers=0
    +actor_rollout_ref.model.override_config.indexer_loss_coeff=0.0
    +actor_rollout_ref.model.override_config.use_fused_lightning_indexer=True
    +actor_rollout_ref.model.override_config.use_fused_rmsnorm=True
    +actor_rollout_ref.model.override_config.use_fused_mhc=False
    +actor_rollout_ref.model.override_config.use_fused_clipped_swiglu=False
    +actor_rollout_ref.model.override_config.use_cache=False
    # +actor_rollout_ref.model.override_config.num_hidden_layers=${NUM_HIDDEN_LAYERS}
    # +actor_rollout_ref.model.override_config.num_hash_layers=3
    # +actor_rollout_ref.model.override_config.n_routed_experts=256
    # actor_rollout_ref.model.external_lib=examples.deepseekv4.register_dcp_loader
    actor_rollout_ref.model.external_lib=fsdp_turbo.models.deepseek.deepseek_v4.modeling
    # +actor_rollout_ref.model.override_config.use_fused_lightning_indexer=True
)

ACTOR=(
    actor_rollout_ref.actor.optim.lr=1e-6    
    actor_rollout_ref.actor.optim.optimizer_impl=fsdp_turbo.memory.swap_optimizer
    actor_rollout_ref.actor.optim.optimizer=AdamWSwap
    'actor_rollout_ref.actor.optim.override_optimizer_config={resident_states_ratio:0.0,param_prefetch:False,chunk_numel:4194304,mem_fraction_static:0.8}'
    actor_rollout_ref.actor.ppo_mini_batch_size=128
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
    actor_rollout_ref.actor.strategy=fsdp_turbo
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1"
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.prefetch_wait_a2a=True"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.backward_prefetch_on_moe_input=True"
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32"
    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=${fsdp_size}"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${ACTOR_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "+${ACTOR_TURBO}.model.use_sparse_flash_attn=True"
    # FSDPTurbo CP
    "${ACTOR_TURBO}.distributed.ulysses_parallel_size=${SP_SIZE}"
    "+${ACTOR_TURBO}.distributed.kv_allgather_parallel_size=${KV_CP_SIZE}"
    "+${ACTOR_TURBO}.distributed.cp_plan.kv_allgather_native=True"
    "+${ACTOR_TURBO}.distributed.cp_plan.ulysses_function_patches=${ULYSSES_FUNCTION_PATCHES}"
    "+${ACTOR_TURBO}.distributed.cp_plan.kv_allgather_function_patches=[]"

    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_efsdp_modules=${EXPERT_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=${ep_dispatcher}"
    "+${ACTOR_TURBO}.distributed.ep_plan.enable_efsdp_prefetch=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.use_swiglu=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.reuse_dispatch_splits=True"
    "+${ACTOR_TURBO}.memory.recompute=True"
    "${ACTOR_TURBO}.distributed.expert_fully_shard_parallel_size=${EXPERT_FSDP_SIZE}"

    "+${ACTOR_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"
    "+${ACTOR_TURBO}.module_patches=${MODULE_PATCHES}"
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.offload_policy=True
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.param_dtype=bf16
    actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32
)

REF=(
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=False
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.strategy=fsdp_turbo
    actor_rollout_ref.ref.fsdp_config.model_dtype=bf16
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1"
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=0"
    "+${REF_TURBO}.distributed.fsdp_plan.prefetch_wait_a2a=True"
    "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32"
    "${REF_TURBO}.distributed.fully_shard_parallel_size=${fsdp_size}"
    "${REF_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${REF_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "+${REF_TURBO}.model.use_sparse_flash_attn=True"
    # FSDPTurbo CP
    "${REF_TURBO}.distributed.ulysses_parallel_size=${SP_SIZE}"
    "+${REF_TURBO}.distributed.kv_allgather_parallel_size=${KV_CP_SIZE}"
    "+${REF_TURBO}.distributed.cp_plan.kv_allgather_native=True"
    "+${REF_TURBO}.distributed.cp_plan.ulysses_function_patches=${ULYSSES_FUNCTION_PATCHES}"
    "+${REF_TURBO}.distributed.cp_plan.kv_allgather_function_patches=[]"

    "+${REF_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.apply_efsdp_modules=${EXPERT_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.ep_plan.dispatcher=${ep_dispatcher}"
    "+${REF_TURBO}.distributed.ep_plan.enable_efsdp_prefetch=True"
    "+${REF_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${REF_TURBO}.distributed.ep_plan.use_swiglu=True"
    "+${REF_TURBO}.memory.recompute=False"
    "${REF_TURBO}.distributed.expert_fully_shard_parallel_size=${EXPERT_FSDP_SIZE}"
    # "+${REF_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"
    "+${REF_TURBO}.module_patches=${MODULE_PATCHES}"
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.offload_policy=True
    actor_rollout_ref.ref.fsdp_config.param_offload=True
)

ROLLOUT=(
    actor_rollout_ref.rollout.ray_actor_max_concurrency=4096
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.distributed_timeout_seconds=600
    +actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_distributed_timeout_seconds=600
    actor_rollout_ref.rollout.ignore_eos=False
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=8192
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp}
    actor_rollout_ref.rollout.data_parallel_size=${gen_dp}
    actor_rollout_ref.rollout.expert_parallel_size=${gen_ep}
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens}
    # Bound KV cache planning to the configured prompt + response budget.
    actor_rollout_ref.rollout.max_model_len=${max_model_len}
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${UPDATE_WEIGHTS_BUCKET_MB}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config={rl_config:{enabled:true}}"
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.enable_sleep_mode_extra_cleanup=True
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.enforce_eager=False
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[4,8,12,16,24,32,48,56,64]"

    # Match the four-layer actor override when constructing the rollout model.
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.num_hidden_layers=${NUM_HIDDEN_LAYERS}
    #+actor_rollout_ref.rollout.engine_kwargs.vllm.max_num_seqs=128
    # async scheduling + TP>1 + sampling causes intermittent corrupted decode logits
    # (train/infer logprob divergence); keep it off for DSV4 rollout.
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False
    +actor_rollout_ref.rollout.engine_kwargs.vllm.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS}
    # async scheduling + TP>1 + sampling causes intermittent corrupted decode logits
    # (train/infer logprob divergence); keep it off for DSV4 rollout.
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False
    actor_rollout_ref.rollout.disable_log_stats=False
    ++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_LOGGING_LEVEL=INFO
    actor_rollout_ref.rollout.load_format="safetensors"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 
    # dump第一个token需要
    # +actor_rollout_ref.rollout.max_new_tokens=1
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger=['console']
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${n_devices_per_node}
    trainer.nnodes=${NNODES}
    trainer.device=${DEVICE}
    trainer.balance_batch=False
    trainer.resume_mode=disable
    trainer.default_local_dir="${CKPTS_DIR}"
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    global_profiler.steps=null
    actor_rollout_ref.actor.profiler.enable=False
    actor_rollout_ref.ref.profiler.enable=False
    actor_rollout_ref.rollout.profiler.enable=False
    trainer.total_epochs=500
    trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-500}
    trainer.use_v1=True
    trainer.v1.trainer_mode=colocate_async
    # trainer.rollout_data_dir=/efs_rl/z00886395/rollout_cache/full/rollout_responses
    # 推理侧dump开关
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config={dump_config_path:"${MSPROBE_INFER_CONFIG}"}
    # actor_rollout_ref.actor.profiler.enable=True
    # actor_rollout_ref.actor.profiler.tool=precision_debugger
    # global_profiler.tool=precision_debugger
    # global_profiler.save_path=${LOG_DIR}/msprobe_train
    # global_profiler.global_tool_config.precision_debugger.config_path=/efs_rl/z00886395/codes/verl/msprobe_tensor_l0.json
    # global_profiler.global_tool_config.precision_debugger.stages=[actor_update]
    # global_profiler.global_tool_config.precision_debugger.strict=True
    # actor_rollout_ref.actor.profiler.save_path=${LOG_DIR}/msprobe_train
    # actor_rollout_ref.actor.profiler.tool_config.precision_debugger.config_path=/efs_rl/z00886395/codes/verl/msprobe_tensor_l0.json
    # actor_rollout_ref.actor.profiler.tool_config.precision_debugger.stages=[actor_update]
)

start_time=$(date -u -d '+8 hours' +'%Y%m%d_%H%M%S')
PROF=(
    # global_profiler.tool=torch_memory
    # global_profiler.steps="[1,2]"
    # global_profiler.save_path=/efs_rl/z00886395/profiling/${start_time}_memory
    # actor_rollout_ref.actor.profiler.enable=True
    # actor_rollout_ref.actor.profiler.all_ranks=False
    # actor_rollout_ref.actor.profiler.ranks="[0]"
    # #actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
    # #actor_rollout_ref.actor.profiler.tool_config.npu.contents=['npu','cpu']
    # #actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
    # #actor_rollout_ref.actor.profiler.tool_config.npu.analysis=False
    # global_profiler.global_tool_config.torch_memory.trace_alloc_max_entries=100000
    # global_profiler.global_tool_config.torch_memory.stack_depth=32

    global_profiler.tool=npu
    global_profiler.steps="[5]"
    global_profiler.save_path=/efs_rl/z00886395/profiling/${start_time}_profiling
    actor_rollout_ref.actor.profiler.enable=True
    actor_rollout_ref.actor.profiler.all_ranks=False
    actor_rollout_ref.actor.profiler.ranks="[0]"
    actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
    actor_rollout_ref.actor.profiler.tool_config.npu.contents=['npu','cpu','memory','module','stack']
    actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
    actor_rollout_ref.actor.profiler.tool_config.npu.analysis=True
)

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        ROLLOUT+=(
            +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
        )
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac


########################### launch ###########################
# DeepSeek V4 training must not use torch grouped_mm on Ascend.  That path
# currently causes ACL vector-core/invalid-GM-address failures during FSDP
# recompute.  Fail early if this safety override is accidentally removed.
if [[ "${DEVICE}" == "npu" ]]; then
    python3 - <<'PY'
import os

import torch
import torch_npu  # noqa: F401

import fsdp_turbo
from fsdp_turbo.ops.sparse_flash_mla.sparse_flash_mla_ascendc import _get_cann_ops
from fsdp_turbo.models.deepseek.deepseek_v4.modeling import DeepseekV4ForCausalLM


expected_repo = os.path.realpath(os.environ["FSDP_TURBO_REPO"])
loaded_package = os.path.realpath(fsdp_turbo.__file__)
if not loaded_package.startswith(expected_repo + os.sep):
    raise RuntimeError(f"Loaded the wrong fsdp_turbo package: {loaded_package}; expected {expected_repo}.")
accelerator = torch.accelerator.current_accelerator()
if accelerator is None or accelerator.type != "npu":
    raise RuntimeError(f"Expected current accelerator npu, got {accelerator}.")
if not callable(getattr(DeepseekV4ForCausalLM, "set_context_parallel_group", None)):
    raise RuntimeError("The registered SFA model does not expose the native CP API.")
cann_ops = _get_cann_ops()
required = ("sparse_flash_mla", "sparse_flash_mla_grad", "sparse_flash_mla_metadata", "sparse_flash_mla_grad_metadata")
missing = [name for name in required if not hasattr(cann_ops, name)]
if missing:
    raise RuntimeError(f"cann_ops_transformer is missing required SparseFlashMla APIs: {missing}")
print(f"SFA preflight passed: {loaded_package}; CANN APIs available (execution verified during training)", flush=True)
PY
    preflight_status=$?
    if (( preflight_status != 0 )); then
        echo "ERROR: env242 NPU SFA preflight failed." >&2
        exit "${preflight_status}"
    fi
fi

set +e
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    '+ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V2_MODEL_RUNNER="1"' \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    +actor_rollout_ref.actor.fsdp_config.router_replay.mode=R3 \
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.router_replay_plan.apply_modules=["model.layers.{*}.mlp"]' \
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.router_replay_plan.num_experts=256 \
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.router_replay_plan.routes_pre_sharded=True \
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True \
    +actor_rollout_ref.actor.fsdp_config.turbo_config.ops.mhc_pre_sinkhorn=ascendc \
    +actor_rollout_ref.actor.fsdp_config.turbo_config.ops.mhc_post=ascendc \
    +actor_rollout_ref.actor.fsdp_config.turbo_config.ops.clipped_swiglu=ascendc \
    +actor_rollout_ref.actor.fsdp_config.turbo_config.ops.rope=ascendc \
    +actor_rollout_ref.actor.fsdp_config.turbo_config.ops.rms_norm=ascendc \
    +actor_rollout_ref.actor.fsdp_config.turbo_config.ops.lightning_indexer_v2=ascendc \
    +actor_rollout_ref.ref.fsdp_config.turbo_config.ops.mhc_pre_sinkhorn=ascendc \
    +actor_rollout_ref.ref.fsdp_config.turbo_config.ops.mhc_post=ascendc \
    +actor_rollout_ref.ref.fsdp_config.turbo_config.ops.clipped_swiglu=ascendc \
    +actor_rollout_ref.ref.fsdp_config.turbo_config.ops.rope=ascendc \
    +actor_rollout_ref.ref.fsdp_config.turbo_config.ops.rms_norm=ascendc \
    +actor_rollout_ref.ref.fsdp_config.turbo_config.ops.lightning_indexer_v2=ascendc \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=2.0 \
    algorithm.rollout_correction.rollout_is_batch_normalize=False \
    algorithm.rollout_correction.rollout_rs=token_k1 \
    'algorithm.rollout_correction.rollout_rs_threshold="0.5_2.0"' \
    algorithm.rollout_correction.bypass_mode=False \
    "$@"
train_status=$?
set -e

exit "${train_status}"
