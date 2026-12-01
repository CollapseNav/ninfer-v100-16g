*English · 中文（见页面下半部分）*

# NInfer — Volta (sm_70) runtime image

Runtime image for the **NInfer** inference engine, built for NVIDIA **Volta / compute capability 7.0
(V100)**. It carries one binary and nothing else — models are mounted from the host:

- `ninfer-serve` — HTTP server: OpenAI Responses / Chat Completions, `/v1/models`, and Anthropic
  Messages endpoints

Serves GGUF-block-quantized `.ninfer` artifacts in place (no conversion on read), with MTP
speculative decoding, an int8 KV cache, prefix reuse, host-side KV tiering, and **KVMem**: a device
KV pool that can be smaller than the logical context, so a 16 GB card carries a 262,144-token
context in 24,576 tokens of device pool. Up to eight concurrent lanes share that pool with per-lane
budgets.

## Requirements

| | |
|---|---|
| GPU | **V100 / sm_70 only** — the binary is compiled for compute capability 7.0, no PTX for other architectures |
| Driver | ≥ 570 (CUDA 12.8 runtime); tested on 580.178.04 |
| Runtime | `--gpus all` (the NVIDIA container toolkit injects `libcuda`), or mount the driver as shown below |
| VRAM | 16 GB runs 27B-class models at 2-bit mixes; see the context table below |
| Models | `.ninfer` artifacts (GGUF block containers), mounted read-only |

Image size: **895 MiB compressed, 2.48 GB on disk**. Base `ubuntu:24.04` plus only the CUDA
libraries the binary links against (`libcublas`, `libcublasLt`, `libcudart`, `libOpenCL` — 869 MB
instead of the full CUDA runtime) and the ffmpeg runtime the media path needs (pulled from Ubuntu's
own packages, not from a bundled closure).

## Quick start — dense KV (fastest for short prompts)

```bash
docker run -d --name ninfer --gpus all --shm-size 64m -p 8080:8080 \
  -v /path/to/models:/models:ro \
  collapsenav/ninfer-v100:v0.2.0 \
  /models/your-model.ninfer \
      --host 0.0.0.0 --port 8080 --model-id my-model \
      --max-context 24576 --kv-capacity 24576 --kv-dtype int8 \
      --prefill-chunk 2048 --max-concurrency 4 --device-state-slots 2 \
      --spec mtp --draft-tokens 3 --cors
```

```bash
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "my-model",
  "messages": [{"role": "user", "content": "Explain what a KV cache is in one sentence."}],
  "max_tokens": 200, "temperature": 0.0,
  "thinking": {"type": "disabled"}}'
```

`model` must match `--model-id`. Thinking is **on by default** for reasoning models; with it on, the
answer arrives in the `reasoning` field and `content` stays empty until the thinking closes.

That profile measures **1,015 prefill tok/s** on four concurrent 15.4K-token prompts (62.1 s wall,
15 s TTFT) and 74 tok/s decode for a single request, on a V100-SXM2-16GB.

## Long context — enable KVMem

One environment variable turns the device pool into a ring over a resident window; the rest of the
KV lives in the pinned host arena.

```bash
docker run -d --name ninfer --gpus all --shm-size 64m -p 8080:8080 \
  -e NINFER_KV_WINDOW=16384 \
  -v /path/to/models:/models:ro \
  collapsenav/ninfer-v100:v0.2.0 \
  /models/your-model.ninfer \
      --host 0.0.0.0 --port 8080 --model-id my-model \
      --max-context 262144 --kv-capacity 24576 --host-kv-mib 12288 \
      --kv-dtype int8 --prefill-chunk 512 --max-concurrency 1 \
      --spec mtp --draft-tokens 3 --cors
```

Size the pool to the **window**, not to the context:

```
pool pages = N × (window + prefill-chunk + sink) + 8        # pages are 64 tokens
```

Startup prints what it resolved — `pages 384/1,536` means the device pool holds 384 of the 1,536
pages the context needs:

```
capacity | KV 24,576 tokens, int8, explicit | pages 384/1,536 | runtime 2.23 GiB | free 4.85 GiB
```

Measured cost of the ring at 128K context on the 8.15 GiB artifact: **−1.0% prefill, −0.2% decode**
against the dense path, for 3.56 GiB of VRAM back (context ceiling ~164K → 262K). It is INT8-only,
and it keeps pages by relevance to the current query — it cannot recall a page that a *later* turn
makes relevant, so multi-turn reuse of spilled history is not free.

More lanes: `--max-concurrency N` partitions the pool per lane, each lane spills its own pages and
never starves the others. Prefill stays serialized, so a second long prompt waits for the first.
Above four lanes either drop `--device-state-slots 0` (halves real concurrency) or pass
`--no-cuda-graph` when combining MTP, otherwise the graph capture fails on `cublasCreate`.

## Flags that matter

| Flag | Notes |
|---|---|
| `NINFER_KV_WINDOW` | **Enables KVMem**, resident window in tokens. Unset = the dense path, bit-identical to upstream |
| `--model-id ID` | The `model` field clients must send |
| `--max-context N` | Per-request context limit; also drives how the KV pool is sized |
| `--kv-capacity N\|auto` | Device KV pool in tokens. Under KVMem it only has to hold the window (`N × (window+chunk+sink) + 8` pages). `auto` leaves 1 GiB of sizing headroom |
| `--host-kv-mib N` | Pinned host KV arena — the demotion target. 262,144 tokens needs ~8.9 GiB, so 12288 |
| `--kv-dtype` | `bf16\|int8\|fp8\|nvfp4\|k8v4`. On Volta use `int8` (1 byte/element); `k8v4` needs NVFP4 storage and is refused, and KVMem requires int8 |
| `--prefill-chunk N` | Prefill granularity; larger is faster but costs workspace. 1024-2048 is the practical range on 16 GB |
| `--spec mtp --draft-tokens N` | Speculative decoding with the artifact's built-in MTP head (`3` is the measured peak) |
| `--max-concurrency N` | 1-8 lanes; each lane needs its own workspace, device state, and a share of the KV pool |
| `--device-state-slots N` | Extra checkpoint capacity beyond the active lanes. `2` is what lets a 12.3 GiB artifact run chunk 2048 at four lanes; `0` is not usable |
| `--vision` | Enables the media path for multimodal artifacts |

A startup that does not fit reports exactly what it needs:

```
kv_capacity is outside the usable range for max_context and max_concurrency (minimum 64 pages)
minimum Engine runtime reservation requires N bytes in addition to 1073741824 bytes
of automatic headroom, but only M bytes are available after weights
```

## Measured on a 16 GB V100

| Profile | Artifact | Context | Device pool | Free VRAM | Result |
|---|---|---:|---|---:|---|
| dense, 4 lanes | 8.15 GiB | 24,576 | 384/1,536 pages | 4.36 GiB | 1,025-1,048 prefill tok/s, 74 decode tok/s |
| dense, 4 lanes | 8.15 GiB | 24,576 | 384/1,536 pages | 4.36 GiB | four 15.4K prompts: 62.1 s wall, 15 s TTFT |
| **KVMem**, 1 lane | 8.15 GiB | 262,144 | 384 pages | 4.85 GiB | 520 prefill / 59.5 decode tok/s, 128K needle correct |
| dense, same prompt | 8.15 GiB | 131,072 | 2,048 pages | 1.29 GiB | 525 prefill / 59.6 decode tok/s |
| KVMem, 2 lanes | 12.3 GiB | 40K each | 544 pages | — | 655/668 prefill, 77/77 decode, both needles correct |
| KVMem, 8 lanes | 8.15 GiB | short | window 1024 | — | **233 tok/s aggregate** (1,024-token outputs), 174 tok/s at 256-token outputs |

Rule of thumb on this card: **1 GiB less weight ≈ 25-35k more tokens of context** at int8 KV; the
ring is what breaks that equation for a *single* request.

## Without the NVIDIA container toolkit

Rootless docker, or a host where the CDI device request does not resolve, can pass the devices and
the driver library directly — the image deliberately does not contain `libcuda.so.1`:

```bash
docker run --rm --device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.1:/opt/ninfer/cuda/libcuda.so.1:ro \
  -v /path/to/models:/models:ro -p 8080:8080 \
  collapsenav/ninfer-v100:v0.2.0 \
  /models/your-model.ninfer --host 0.0.0.0 \
  --max-context 8192 --kv-capacity 8192 --kv-dtype int8 --prefill-chunk 512 \
  --max-concurrency 1 --spec mtp --draft-tokens 3
```

## Artifact formats

GGUF block types are stored byte-for-byte as llama.cpp wrote them (`gguf_blocks_v1`), mixed freely
per tensor: `Q2_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
`IQ3_XXS`, `IQ3_S`, `IQ4_XS`, plus `bf16`/`fp32` auxiliary tensors. `Q3_K`, `Q8_0` and `IQ4_NL` are
not accepted yet.

## Tags

| Tag | Contents |
|---|---|
| `v0.2.0`, `latest` | KVMem ring, multi-lane budgets, admission fix — current |
| `cu128-kvmem-20261201` | Same image, dated tag |
| `cu128-kvmem-20261011/12/13`, `cu128-slim` | Earlier images: dense KV only, no KVMem, older flag set |

Built from the `ninfer-v100-16g` fork (CUDA 12.8.1, `CMAKE_CUDA_ARCHITECTURES=70`) with the
`Dockerfile.hub` recipe. The build environment is a separate image and is not published.

---

# NInfer — Volta (sm_70) 运行时镜像

**NInfer** 推理引擎的运行时镜像，为 NVIDIA **Volta / compute capability 7.0（V100）** 构建。
镜像里只有一个二进制，模型从宿主机挂载：

- `ninfer-serve` —— HTTP 服务：OpenAI Responses / Chat Completions、`/v1/models`，以及 Anthropic
  Messages 端点

直接就地读取 GGUF 块量化的 `.ninfer` 产物（读取时不做转换），支持内置 MTP 投机解码、int8 KV 缓存、
前缀复用、主机侧 KV 分层，以及 **KVMem**：设备侧 KV 池可以小于逻辑上下文，于是 16 GB 卡能用
24,576 tokens 的设备池承载 262,144 tokens 的上下文。最多 8 个并发通道按 lane 分预算共享这个池。

## 运行要求

| | |
|---|---|
| GPU | **仅 V100 / sm_70** —— 二进制只为 compute capability 7.0 编译，没有其它架构的 PTX |
| 驱动 | ≥ 570（CUDA 12.8 runtime）；实测 580.178.04 |
| 运行时 | `--gpus all`（由 NVIDIA container toolkit 注入 `libcuda`），或用下面的手动挂载方式 |
| 显存 | 16 GB 可跑 27B 级、2 bit 左右的混合量化；上下文上限见下表 |
| 模型 | `.ninfer` 产物（GGUF 块容器），只读挂载即可 |

镜像体积：**压缩后 895 MiB，落盘 2.48 GB**。基底是 `ubuntu:24.04`，只带二进制 ldd 闭包里的 CUDA 库
（`libcublas`、`libcublasLt`、`libcudart`、`libOpenCL`，共 869 MB，而非完整 CUDA runtime），以及媒体通路
需要的 ffmpeg 运行库（用 Ubuntu 自己的包，不打包私有闭包）。

## 快速启动 —— 稠密 KV（短提示最快）

```bash
docker run -d --name ninfer --gpus all --shm-size 64m -p 8080:8080 \
  -v /path/to/models:/models:ro \
  collapsenav/ninfer-v100:v0.2.0 \
  /models/your-model.ninfer \
      --host 0.0.0.0 --port 8080 --model-id my-model \
      --max-context 24576 --kv-capacity 24576 --kv-dtype int8 \
      --prefill-chunk 2048 --max-concurrency 4 --device-state-slots 2 \
      --spec mtp --draft-tokens 3 --cors
```

```bash
curl -s http://127.0.0.1:8080/v1/models
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "my-model",
  "messages": [{"role": "user", "content": "用一句话说明什么是 KV cache"}],
  "max_tokens": 200, "temperature": 0.0,
  "thinking": {"type": "disabled"}}'
```

请求里的 `model` 必须等于 `--model-id`。推理模型**默认开启思考模式**：开启时答案在 `reasoning` 字段里，
`content` 在思考结束前是空的。

这个配置在 V100-SXM2-16GB 上实测：四个并发的 15.4K tokens 请求，**预填充 1,015 tok/s**（总墙钟 62.1 s，
TTFT 15 s），单请求解码 74 tok/s。

## 长上下文 —— 打开 KVMem

一个环境变量就能把设备池变成"驻留窗口 + 环形换出"，其余 KV 放在锁页的主机内存里。

```bash
docker run -d --name ninfer --gpus all --shm-size 64m -p 8080:8080 \
  -e NINFER_KV_WINDOW=16384 \
  -v /path/to/models:/models:ro \
  collapsenav/ninfer-v100:v0.2.0 \
  /models/your-model.ninfer \
      --host 0.0.0.0 --port 8080 --model-id my-model \
      --max-context 262144 --kv-capacity 24576 --host-kv-mib 12288 \
      --kv-dtype int8 --prefill-chunk 512 --max-concurrency 1 \
      --spec mtp --draft-tokens 3 --cors
```

池子按**窗口**算，不按上下文算：

```
池页数 = N × (window + prefill-chunk + sink) + 8        # 1 页 = 64 tokens
```

启动日志会打印解析结果 —— `pages 384/1,536` 表示设备池只装 1,536 页上下文里的 384 页：

```
capacity | KV 24,576 tokens, int8, explicit | pages 384/1,536 | runtime 2.23 GiB | free 4.85 GiB
```

8.15 GiB 产物在 128K 上下文下的实测代价：**预填充 −1.0%、解码 −0.2%**，换回 3.56 GiB 显存
（上下文上限从 ~164K 提到 262K）。代价与限制：只支持 INT8 KV；按当前 query 的相关性保留页面，
但无法"召回"——某个页面如果在之后的对话轮次里才变得相关，是拿不回来的。

多 lane：`--max-concurrency N` 把池子按 lane 分预算，每条 lane 只换出自己的页，不会饿死别人；预填充仍是
串行的，第二个长请求要等第一个预填完。超过 4 lane 且要开 MTP 时，要么用 `--device-state-slots 0`
（会把真实并发砍半），要么加 `--no-cuda-graph`，否则图捕获会在 `cublasCreate` 处失败。

## 关键参数

| 参数 | 说明 |
|---|---|
| `NINFER_KV_WINDOW` | **打开 KVMem**，单位为 tokens 的驻留窗口。不设 = 稠密路径，与上游逐位一致 |
| `--model-id ID` | 客户端 `model` 字段必须与它一致 |
| `--max-context N` | 单请求上下文上限；同时决定 KV 池的规划规模 |
| `--kv-capacity N\|auto` | 设备 KV 池（tokens）。开 KVMem 后只需装下窗口（`N × (window+chunk+sink) + 8` 页）。`auto` 保留 1 GiB sizing headroom |
| `--host-kv-mib N` | 锁页主机 KV 区，也是换出目标。262,144 tokens 约需 8.9 GiB，所以给 12288 |
| `--kv-dtype` | `bf16\|int8\|fp8\|nvfp4\|k8v4`。Volta 上用 `int8`；`k8v4` 需要 NVFP4 存储会被拒绝，KVMem 也只支持 int8 |
| `--prefill-chunk N` | 预填充分块；越大越快但 workspace 吃显存。16 GB 卡上 1024-2048 是实用区间 |
| `--spec mtp --draft-tokens N` | 用产物内置的 MTP 头做投机解码（`3` 是实测峰值） |
| `--max-concurrency N` | 1-8 条 lane；每条都要独立 workspace、device state，以及 KV 池的一份预算 |
| `--device-state-slots N` | 超出活动 lane 的额外 checkpoint 容量。`2` 才能让 12.3 GiB 产物在 4 lane 下跑 chunk 2048；`0` 不可用 |
| `--vision` | 打开多模态产物的媒体通路 |

装不下时启动会直接说清原因：

```
kv_capacity is outside the usable range for max_context and max_concurrency (minimum 64 pages)
minimum Engine runtime reservation requires N bytes in addition to 1073741824 bytes
of automatic headroom, but only M bytes are available after weights
```

## 16 GB V100 上的实测

| 配置 | 产物 | 上下文 | 设备池 | 空闲显存 | 结果 |
|---|---|---:|---|---:|---|
| 稠密，4 lane | 8.15 GiB | 24,576 | 384/1,536 页 | 4.36 GiB | 预填充 1,025-1,048 tok/s，解码 74 tok/s |
| 稠密，4 lane | 8.15 GiB | 24,576 | 384/1,536 页 | 4.36 GiB | 四个 15.4K 提示：总墙钟 62.1 s，TTFT 15 s |
| **KVMem**，1 lane | 8.15 GiB | 262,144 | 384 页 | 4.85 GiB | 预填充 520 / 解码 59.5 tok/s，128K needle 正确 |
| 稠密，同一提示 | 8.15 GiB | 131,072 | 2,048 页 | 1.29 GiB | 预填充 525 / 解码 59.6 tok/s |
| KVMem，2 lane | 12.3 GiB | 各 40K | 544 页 | — | 预填充 655/668，解码 77/77，两个 needle 都正确 |
| KVMem，8 lane | 8.15 GiB | 短 | window 1024 | — | **聚合 233 tok/s**（1024-token 输出），256-token 输出时 174 tok/s |

这张卡上的经验值：**权重每减 1 GiB ≈ 上下文多开 25-35k tokens**（int8 KV）；环形池是那个等式对
*单请求*失效的地方。

## 没有 NVIDIA container toolkit 时

rootless docker，或者 CDI 设备请求解析不了的宿主机，可以直接传设备和驱动库 —— 镜像里刻意不含
`libcuda.so.1`：

```bash
docker run --rm --device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.1:/opt/ninfer/cuda/libcuda.so.1:ro \
  -v /path/to/models:/models:ro -p 8080:8080 \
  collapsenav/ninfer-v100:v0.2.0 \
  /models/your-model.ninfer --host 0.0.0.0 \
  --max-context 8192 --kv-capacity 8192 --kv-dtype int8 --prefill-chunk 512 \
  --max-concurrency 1 --spec mtp --draft-tokens 3
```

## 支持的产物格式

GGUF 块类型按 llama.cpp 写入的原样存储（`gguf_blocks_v1`），且可逐张量混合：
`Q2_K`、`Q4_K`、`Q5_K`、`Q6_K`、`Q4_0`、`IQ1_S`、`IQ1_M`、`IQ2_XXS`、`IQ2_XS`、`IQ2_S`、`IQ3_XXS`、
`IQ3_S`、`IQ4_XS`，外加 `bf16`/`fp32` 辅助张量。`Q3_K`、`Q8_0`、`IQ4_NL` 目前不接受。

## 标签

| Tag | 内容 |
|---|---|
| `v0.2.0`、`latest` | 含 KVMem 环、多 lane 预算、准入修复 —— 当前版本 |
| `cu128-kvmem-20261201` | 同一镜像的日期标签 |
| `cu128-kvmem-20261011/12/13`、`cu128-slim` | 早期镜像：只有稠密 KV、无 KVMem、参数集较旧 |

由 `ninfer-v100-16g` 分支（CUDA 12.8.1，`CMAKE_CUDA_ARCHITECTURES=70`）配合 `Dockerfile.hub` 构建。
构建环境是另一个镜像，未发布。
