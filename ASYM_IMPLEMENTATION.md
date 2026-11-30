# Asym 实现报告

基线为 vLLM `v0.17.0`（`b31e9326a7d9394aab8c767f8ebe225c65594b60`），开发分支为
`feat/asym-serving`。默认采用原生 LoRA 配置和路径。启用 Asym 后，当前支持单 Worker、
TP=1 的 CUDA V1 文本生成，模型需为未量化的稠密解码器，模型和 LoRA 使用同一种
BF16 或 FP16。启动时需要提供同基座、同秩的 PEFT 参考适配器。不同源适配器的已有
投影须与参考 A 相同，省略的投影按 B 为零处理。适配器 ID 与路径绑定，更新权重时使用
新的 ID。

## 模块入口

| 模块 | 文件与入口 |
| --- | --- |
| 配置与请求 | `vllm/lora/asym/config.py::AsymConfig`、`LoRAConfig.asym_mode`、`EngineArgs` 的 `--asym-config`、`LoRARequest.canonical_combo_key()` |
| Shared-A 和 Host B | `shared_storage.py::SharedStorage.initialize/add_adapter`、`host_bank.py::HostBBank`，统一 GPU B 布局为 `[slots, elements]` |
| 执行路径 | `augmented_proj.py::install_augmented_projections`、`ProjectionWorkspace.update`、`b_kernels.py` 的两个带 Fake 实现的 custom op。模型加载完成后立即安装，先于 Worker 的 KV 容量测算 |
| 物化与标定 | `materializer.py::merge_weighted_bf16/gpu_merge_b_weighted/HardwareCostCalibrator`、`csrc/cpu_merge_bf16.cpp`。原生 CPU BF16 优先使用 OpenMP；FP16 或编译不可用时用 PyTorch FP32 累加 |
| 缓存与调度 | `cache_manager.py::AsymCacheManager`、`async_prep.py::AsyncPrepManager`、`scheduler_ext.py::AsymSchedulerExt`、`integration.py::SchedulerAsym.update`、`runtime.py::AsymWorkerRuntime.synchronize/bind` |
| 指标与测试 | `metrics.py::AsymMetrics.snapshot/to_json/write_json`、`tests/lora/test_asym_unit.py`、`tests/lora/test_asym_gpu_smoke.py` |

EngineCore 使用执行器 RPC 提交准备任务并查询槽位就绪状态，Worker 保存物理槽位、
事件和执行引用。V1 前端的 `LoRARequest` 使用 msgspec，`SchedulerOutput` 由执行器
传输，新增配方字段只包含字符串、整数、浮点数和容器。准备线程使用独立 CUDA 流，
计算流在执行前等待对应事件。临时工作缓冲区跨层共享，返回的层输出独立持有存储，
供残差连接和 CUDA Graph 重放使用。

组合键按 **ID 和权重四舍五入到六位小数**排序。计算使用 FP32 权重；若权重只在第六位
小数之后有差异，物化缓存按此键复用第一个已准备的结果。

## 配置与消融

可将 `AsymConfig` 实例或字典传入 `EngineArgs(asym_config=...)`，或使用
`--asym-config '{"mode":"ours","shared_a_path":"/adapters/1","adapter_paths":{"1":"/adapters/1","2":"/adapters/2"},"b_cache_slots":12}'`。
单适配器请求可用常规 `LoRARequest` 按路径加载。组合请求引用已注册的源 ID，例如
`LoRARequest("blend", 101, composite_lora_ids=(1, 2), composite_weights=(0.75, -0.25))`。

| 配置 | 默认值和行为 |
| --- | --- |
| `mode` | `off` 调用原生 LoRA；`shared_a_storage` 使用共享存储和原生 shrink/expand；`shared_a_aug` 使用增广和单 B 执行；`direct_sa` 缓存原子 B 并直接加权执行；`cpu_full` 使用 CPU 物化并持久缓存组合；`gpu_full` 使用 GPU 物化和共池 LRU；`ours` 使用成本启发式与价值缓存 |
| `shared_a_path`、`adapter_paths` | 默认分别为 `None`、空映射。启用时提供参考路径；映射预注册 ID 与 PEFT 路径 |
| `b_direct_max_m` | `256`。小 M 用 Direct SIMT，大 M 用 grouped。单 B 用原生 grouped，多 B 用按原子槽分组的加权实现 |
| `b_cache_slots`、`ephemeral_slots` | 总预算默认取 `max_loras`，`ours` 默认从预算中留 8 个瞬态槽并保留至少 1 个持久槽。强制 GPU 物化需要持久区至少能同时容纳所有源和目标，`direct_sa` 至少需要容纳所有源 |
| `cpu_merge_threads` | `4`。单准备线程提交 CPU 工作，每次原生合并使用这个 OpenMP 线程预算 |
| `enable_ephemeral_bypass`、`enable_async_prep` | 均默认开启；前者用于 `ours`，后者可关闭以同步准备 |
| `eviction_policy`、`merge_placement` | `ours` 默认为 `value`、`auto`，可改为 `lru` 或绑定 CPU/GPU |
| `prefetch_window`、`starvation_threshold_ms` | 默认 `16`、`2000.0` |
| `t_h2d_ms` | `0.6` |
| `t_cpu_merge_per_b_ms`、`t_cpu_merge_base_ms` | `0.5`、`0.1` |
| `t_gpu_merge_per_b_ms`、`t_gpu_merge_base_ms` | `0.06`、`0.05` |
| `metrics_path` | 默认 `None`。设置后 Worker 正常退出时写 JSON，也可用 `llm.collective_rpc("asym_metrics")` 获取快照 |

成本参数以毫秒计。可通过配置覆盖，或用
`HardwareCostCalibrator.from_measurements(h2d_ms, cpu_merge_ms, gpu_merge_ms)`
拟合外部提供的样本。

## 验证

- CPU 测试使用 `python -m pytest --noconftest -q tests/lora/test_asym_unit.py`，
  **21 通过**。覆盖默认配置哈希、两种序列化边界、算子 Fake 实现、带负权的 BF16
  C++ 和 PyTorch 合并、容量与驱逐、瞬态晋升、成本交叉、准备去重与计算事件期间的槽位保护。
- Python 语法检查、Ruff、`git diff --check`、GCC C++17 语法检查（分别启用和停用
  OpenMP）通过。CPU 源码检出未生成 `vllm._version`，pytest 有一条版本元数据警告。
- GPU 冒烟文件准备了旧 W 存储释放、图捕获与重放以及七种列出的模式下的四请求验证。
  GPU 路径未执行，显存回收、CUDA Graph 和端到端数值一致性待实机确认。

GPU 服务器安装 vLLM CUDA 构建及仓库测试依赖后，在仓库根目录运行：

```bash
CUDA_VISIBLE_DEVICES=0 python -m pytest -q tests/lora/test_asym_gpu_smoke.py
```

## Git 变更统计

下面是包含新增文件、排除本报告的 `git diff --stat`。实现新增行约 90% 位于
`vllm/lora/asym/`，测试单独统计。

```text
 MANIFEST.in                                        |   1 +
 setup.py                                           |   1 +
 tests/lora/test_asym_gpu_smoke.py                  | 285 +++++++++++
 tests/lora/test_asym_unit.py                       | 497 +++++++++++++++++++
 .../passes/utility/fix_functionalization.py        |  14 +
 vllm/config/lora.py                                |  25 +
 vllm/engine/arg_utils.py                           |   8 +-
 vllm/lora/asym/__init__.py                         |   3 +
 vllm/lora/asym/_gpu_merge.py                       |  35 ++
 vllm/lora/asym/async_prep.py                       | 111 +++++
 vllm/lora/asym/augmented_proj.py                   | 304 ++++++++++++
 vllm/lora/asym/b_kernels.py                        | 334 +++++++++++++
 vllm/lora/asym/cache_manager.py                    | 297 +++++++++++
 vllm/lora/asym/config.py                           |  54 ++
 vllm/lora/asym/csrc/cpu_merge_bf16.cpp             |  49 ++
 vllm/lora/asym/host_bank.py                        |  84 ++++
 vllm/lora/asym/integration.py                      | 119 +++++
 vllm/lora/asym/materializer.py                     | 330 +++++++++++++
 vllm/lora/asym/metrics.py                          |  57 +++
 vllm/lora/asym/runtime.py                          | 548 +++++++++++++++++++++
 vllm/lora/asym/scheduler_ext.py                    | 104 ++++
 vllm/lora/asym/shared_storage.py                   | 223 +++++++++
 vllm/lora/layers/base_linear.py                    |  23 +-
 vllm/lora/layers/column_parallel_linear.py         |  13 +-
 vllm/lora/lora_model.py                            |   5 +-
 vllm/lora/model_manager.py                         |  13 +-
 vllm/lora/ops/triton_ops/kernel_utils.py           |   2 +-
 vllm/lora/ops/triton_ops/lora_expand_op.py         |   8 +-
 vllm/lora/ops/triton_ops/lora_shrink_op.py         |   6 +-
 vllm/lora/ops/triton_ops/utils.py                  |  11 +-
 vllm/lora/request.py                               |  38 +-
 vllm/lora/worker_manager.py                        |   3 +
 vllm/v1/core/kv_cache_utils.py                     |   9 +
 vllm/v1/core/sched/output.py                       |   4 +
 vllm/v1/core/sched/scheduler.py                    |  80 ++-
 vllm/v1/engine/core.py                             |  23 +-
 vllm/v1/engine/input_processor.py                  |   5 +
 vllm/v1/worker/gpu_model_runner.py                 |  15 +-
 vllm/v1/worker/gpu_worker.py                       |  28 ++
 39 files changed, 3735 insertions(+), 34 deletions(-)
```
