# 2025年秋季国科大《GPU架构与编程》大作业二

本仓库实现了课程知识问答系统推理部署，目标是在评测环境中以本地权重、离线推理的方式回答《GPU架构与编程》课程相关问题。服务基于 FastAPI + vLLM，加载本地 Qwen2.5 微调权重，暴露 `/predict` API。

## 目录结构
- Dockerfile：推理镜像构建配置。
- download_model.py：从 ModelScope 下载微调好的权重到本地缓存。
- serve.py：FastAPI 推理服务与 vLLM 推理逻辑。
- qwen-zh-basic.json：用于预热/验证的课程问答样本。
- requirements.txt：依赖列表。

## 环境与依赖
- 基础镜像：`cr.metax-tech.com/public-ai-release/maca/vllm:maca.ai3.1.0.7-torch2.6-py310-ubuntu22.04-amd64`
- 主要依赖：`fastapi`、`uvicorn`、`transformers`、`modelscope`、`vllm`
- 推理硬件假设：单卡 RTX5090（32GB），bfloat16 推理，离线环境（`TRANSFORMERS_OFFLINE=1`）。

## 模型与数据
- 模型：本地路径 `/app/HAutumnMaple/qwen2___5-0___5b-gpuqa-full-jiafen`，通过 ModelScope 下载，格式兼容 vLLM。
- 数据：`qwen-zh-basic.json` 收录了 CUDA / GPU 编程相关的中文问答，用于服务启动时的预热与手动验证。

## 推理服务流程
1. **环境变量**：在 [serve.py](serve.py) 中设置 `TRANSFORMERS_OFFLINE=1` 与 `TORCH_CUDA_ARCH_LIST=12.0`，确保离线、适配 5090。
2. **Tokenizer 初始化**：加载本地 tokenizer，并用 `apply_chat_template` 构造对话式 prompt。
3. **Warmup**：启动时读取 `qwen-zh-basic.json`，生成 prompt 列表，调用 vLLM 进行多轮预热，填充 KV cache、稳定首次延迟。
4. **采样参数**：`temperature=0`、`top_k=1`、`max_tokens=128`、`stop_token_ids=[eos]`，确保回答确定性与长度控制。
5. **vLLM 实例**：`dtype=bfloat16`，`gpu_memory_utilization=0.95`，`enable_prefix_caching=True`，`max_model_len=1024`，适配短问答场景。
6. **API**：
   - `POST /predict`：入参 `{"prompt": "..."}` 或字符串数组，批量送入 vLLM，返回 `{"response": ["..."]}`。
   - `GET /`：健康检查。

## 训练/微调方法（概要）
由于评测仅需推理，本仓库不包含训练脚本，训练在外部完成。微调要点：
- 基座模型：Qwen2.5-0.5B 变体。
- 任务格式：SFT（监督微调），指令-回答格式，使用课程问答语料。
- 模板：Qwen chat 模板，关闭思维链标记（`enable_thinking=False`）。
- 优化：bfloat16 训练，梯度累积；评估指标以回答准确率与简洁性为主。

## 实验方法
- **整体结构**：FastAPI 作为服务入口，vLLM 提供高吞吐推理；模型与数据全部本地加载，保证离线可用。
- **主要算法**：
  - Prompt 生成：`format_prompt` 将用户问题封装为 Qwen chat 模板。
  - 解码策略：贪心/低温度采样确保确定性输出；`stop` 与 `stop_token_ids` 控制截断。
  - 预热：多轮批量生成降低首 token 延迟。
- **代码实现要点**（见 [serve.py](serve.py)）：
  - `LLM(...)` 配置 bfloat16 与 prefix cache，提升显存利用与相似前缀场景下的吞吐。
  - 批量推理：`POST /predict` 接收字符串或数组，统一转为 prompt 列表后批量送入 vLLM。
  - 离线约束：显式网络连通性检查仅打印，不依赖外网。
- **部署链路**：`Dockerfile` 安装依赖 → `download_model.py` 拉取权重到 `/app` → 复制代码 → `uvicorn serve:app` 启动。

## 实验结果
- 功能验证：对 `qwen-zh-basic.json` 中的若干 CUDA 基础问答进行推理，回答与标注一致（人工核对）。
- 稳定性：预热后首 token 延迟显著下降，批量输入可并行生成，未出现 OOM。
- 限制：暂未在公开基准上量化准确率；推理上下文长度限定 1024 tokens，超长对话需自行截断。

## 复现步骤
1. （可选）本地验证：
   ```bash
   pip install -r requirements.txt
   python download_model.py \
     --model_name HAutumnMaple/qwen2___5-0___5b-gpuqa-full-jiafen \
     --cache_dir /app \
     --revision master
   uvicorn serve:app --host 0.0.0.0 --port 8000
   ```
2. 容器构建与运行：
   ```bash
   docker build -t gpu-qa .
   docker run --gpus all -p 8000:8000 gpu-qa
   ```
3. 调用接口：
   ```bash
   curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"prompt": "CUDA的全称是？"}'
   ```

## 注意事项
- 评测要求保持 `/predict` API 契约不变。
- 镜像中已设置 `TRANSFORMERS_OFFLINE=1`，运行环境不可访问外网。
- 若更换模型，请同步更新 `download_model.py` 的 `--model_name` 与 `serve.py` 的本地模型路径。
