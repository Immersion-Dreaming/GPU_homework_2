# # for GPU
# FROM swr.cn-north-4.myhuaweicloud.com/ddn-k8s/docker.io/vllm/vllm-openai:v0.11.0

# # 清除原有的ENTRYPOINT，非常重要，避免CMD被覆盖
# ENTRYPOINT []
# # 设置工作目录
# WORKDIR /app

# # 复制依赖文件并安装依赖
# # 这一步单独做可以利用Docker的层缓存机制，如果requirements.txt不变，则不会重新安装
# COPY requirements.txt .
# RUN pip config set global.index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
# RUN pip install --no-cache-dir -r requirements.txt


# COPY download_model.py . 
# RUN python3 download_model.py

# # 复制项目中的所有其他文件
# COPY . .

# # 声明容器对外暴露的端口
# EXPOSE 8000

# # 容器启动时运行的命令
# # 使用uvicorn启动FastAPI服务，并监听所有网络接口的8000端口
# CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]

FROM cr.metax-tech.com/public-ai-release/maca/vllm:maca.ai3.1.0.7-torch2.6-py310-ubuntu22.04-amd64


WORKDIR /app

ENV OMP_NUM_THREADS=4

COPY requirements.txt  .
COPY download_model.py .

ENV PATH="/opt/conda/bin:$PATH"

RUN pip install --no-cache-dir -r requirements.txt

RUN python download_model.py \
        --model_name HAutumnMaple/qwen2___5-0___5b-gpuqa-full-jiafen \
        --cache_dir /app \
        --revision master

EXPOSE 8000

COPY . .

CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
