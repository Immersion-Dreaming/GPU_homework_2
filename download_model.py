# import os
# from modelscope import snapshot_download
# from pathlib import Path

# # 设置使用 ModelScope
# model_name = "HAutumnMaple/qwen2.5-3B-gpu-qa-sft"
# local_model_path = "./local-model"

# print(f"开始下载模型 {model_name} 到 {local_model_path}...")

# # 尝试使用 ModelScope 的镜像
# model_dir = snapshot_download(
#     model_id=model_name,
#     cache_dir=local_model_path,
#     revision="master"
# )

# # 获取当前文件的绝对路径
# current_file = Path(__file__).resolve()

# # 获取当前文件所在的文件夹路径
# current_dir = current_file.parent

# print(f"当前文件: {current_file}")
# print(f"所在目录: {current_dir}")

# print(f"通过 ModelScope 下载完成: {model_dir}")



import argparse
from modelscope import HubApi
from modelscope import snapshot_download

def parse_args():
    parser = argparse.ArgumentParser(description='Download model parameters settings')
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen3-1.7B', 
                       help='Model name in format: organization/model_name')
    parser.add_argument('--cache_dir', type=str, default='./', 
                       help='Directory to save the model')
    parser.add_argument('--revision', type=str, default='master', 
                       help='Model revision/version')
    return parser.parse_args()

if __name__ == "__main__":
    # api = HubApi()
    # api.login('YOUR_MODELSCOPE_ACCESS_TOKEN')
    sh_args = parse_args()
    model_dir = snapshot_download(
        sh_args.model_name,
        cache_dir=sh_args.cache_dir,
        revision=sh_args.revision
    )
    print("Model download successful!")
    print(f"Model saved at: {model_dir}")
