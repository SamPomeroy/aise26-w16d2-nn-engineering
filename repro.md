## Reproducibility

Random seed:
- torch.manual_seed(42)

Environment:
- Python 3.x
- torch
- torchvision

Commands to reproduce:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python test_layers.py
python train.py

Note: I used an LLM (ChatGPT) as a learning companion to help clarify
concepts and troubleshoot during development. All code was written
and executed by me.
