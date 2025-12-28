import json
import os

def create_colab_notebook():
    notebook = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {
                    "name": "ipython",
                    "version": 3
                },
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    # Helper to add a code cell
    def add_cell(source_lines):
        notebook["cells"].append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source_lines
        })
    
    # Helper to add a markdown cell
    def add_markdown(source_lines):
        notebook["cells"].append({
            "cell_type": "markdown",
            "metadata": {},
            "source": source_lines
        })

    # 1. Setup Cell
    add_markdown(["# Agent AI - From Scratch (Colab Version)\n", "Run these cells to setup the environment and files."])
    add_cell([
        "# Install dependencies",
        "!pip install torch numpy tqdm requests nltk networkx pypdf",
        "# Install PyTorch XLA for TPU (only if using TPU runtime)",
        "import os",
        "if 'COLAB_TPU_ADDR' in os.environ:",
        "    !pip install cloud-tpu-client==0.10 torch-xla http://storage.googleapis.com/tpu-pytorch/wheels/colab/torch_xla-2.0-cp310-cp310-linux_x86_64.whl"
    ])

    # 2. File Creation Cells
    files_to_sync = [
        "requirements.txt",
        "model/config.py",
        "model/tokenizer.py",
        "model/transformer.py",
        "train/dataset.py",
        "train/train.py",
        "agent/inference.py",
        "agent/runner.py"
    ]

    add_cell(["import os\n", "os.makedirs('model', exist_ok=True)\n", "os.makedirs('train', exist_ok=True)\n", "os.makedirs('agent', exist_ok=True)"])

    for filepath in files_to_sync:
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                content = f.read()
            add_cell([f"%%writefile {filepath}\n", content])
        else:
            print(f"Warning: {filepath} not found locally.")

    # 3. TPU Training Script
    # We create a specific training script for TPU that uses torch_xla
    train_tpu_code = [
        "import torch",
        "import torch_xla.core.xla_model as xm",
        "import torch_xla.distributed.parallel_loader as pl",
        "from train.train import train as train_cpu",
        "from model.config import ModelConfig",
        "from model.transformer import GPT",
        "from model.tokenizer import AdvancedTokenizer",
        "from train.dataset import TextDataset",
        "from torch.utils.data import DataLoader",
        "import requests",
        "import os",
        "",
        "def train_tpu():",
        "    print('Setting up TPU...')",
        "    device = xm.xla_device()",
        "    config = ModelConfig()",
        "    config.device = device",
        "    ",
        "    # Load Data",
        "    data_path = 'input.txt'",
        "    if not os.path.exists(data_path):",
        "        url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'",
        "        with open(data_path, 'w') as f: f.write(requests.get(url).text)",
        "    with open(data_path, 'r') as f: text = f.read()",
        "    ",
        "    tokenizer = AdvancedTokenizer(vocab_size=5000)",
        "    tokenizer.train(text)",
        "    config.vocab_size = len(tokenizer.word_to_id)",
        "    ",
        "    model = GPT(config).to(device)",
        "    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)",
        "    ",
        "    dataset = TextDataset(text, tokenizer, config)",
        "    # TPU Loader",
        "    train_sampler = torch.utils.data.distributed.DistributedSampler(",
        "        dataset, num_replicas=xm.xrt_world_size(), rank=xm.get_ordinal(), shuffle=True)",
        "    dataloader = DataLoader(dataset, batch_size=config.batch_size, sampler=train_sampler)",
        "    para_loader = pl.ParallelLoader(dataloader, [device])",
        "    ",
        "    model.train()",
        "    print('Starting TPU Training...')",
        "    for i, (x, y) in enumerate(para_loader.per_device_loader(device)):",
        "        if i >= 500: break",
        "        logits, loss = model(x, y)",
        "        optimizer.zero_grad()",
        "        loss.backward()",
        "        xm.optimizer_step(optimizer) # TPU Step",
        "        if i % 10 == 0:",
        "            xm.master_print(f'Step {i} Loss: {loss.item()}')",
        "    ",
        "    print('Saving model...')",
        "    # Save Portable Checkpoint",
        "    checkpoint = {",
        "        'model_state_dict': model.state_dict(),",
        "        'config': config,",
        "        'vocab': tokenizer.word_to_id,",
        "        'vocab_size': config.vocab_size",
        "    }",
        "    xm.save(checkpoint, 'sail.pt')",
        "",
        "if __name__ == '__main__':",
        "    train_tpu()"
    ]
    add_cell(["%%writefile train/train_tpu.py\n"] + [line + "\n" for line in train_tpu_code])

    # 4. Training Execution Cell
    add_markdown(["## Training\n", "Select Runtime > Change runtime type > TPU (or GPU)."])
    
    run_cell_code = [
        "import os",
        "if 'COLAB_TPU_ADDR' in os.environ:",
        "    print('TPU detected! Running TPU training...')",
        "    # Patch config for TPU size",
        "    code = open('model/config.py').read()",
        "    code = code.replace(\"device: str = 'cpu'\", \"device: str = 'cuda'\") # Placeholder, code overrides",
        "    code = code.replace(\"n_embd: int = 128\", \"n_embd: int = 512\")",
        "    code = code.replace(\"n_layer: int = 4\", \"n_layer: int = 8\")",
        "    code = code.replace(\"n_head: int = 4\", \"n_head: int = 8\")",
        "    code = code.replace(\"block_size: int = 64\", \"block_size: int = 512\")",
        "    with open('model/config.py', 'w') as f: f.write(code)",
        "    ",
        "    !python -m train.train_tpu",
        "else:",
        "    print('No TPU detected. Using GPU/CPU...')",
        "    # Patch config for GPU",
        "    code = open('model/config.py').read()",
        "    code = code.replace(\"device: str = 'cpu'\", \"device: str = 'cuda'\")",
        "    code = code.replace(\"n_embd: int = 128\", \"n_embd: int = 384\")",
        "    code = code.replace(\"n_layer: int = 4\", \"n_layer: int = 6\")",
        "    code = code.replace(\"n_head: int = 4\", \"n_head: int = 6\")",
        "    code = code.replace(\"block_size: int = 64\", \"block_size: int = 256\")",
        "    with open('model/config.py', 'w') as f: f.write(code)",
        "    !python -m train.train"
    ]
    add_cell(run_cell_code)

    # 5. Inference Cell
    add_markdown(["## Inference\n", "Interact with your agent."])
    add_cell(["!python -m agent.runner"])

    # Write notebook
    with open('agent_ai_colab.ipynb', 'w') as f:
        json.dump(notebook, f, indent=2)
    
    print("Notebook 'agent_ai_colab.ipynb' created successfully!")

if __name__ == "__main__":
    create_colab_notebook()
