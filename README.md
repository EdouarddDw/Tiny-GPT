# Causal Transformer Chatbot: Training and Representation Analysis

## Description
This project trains a decoder-only causal transformer chatbot on OpenAssistant conversations and studies how internal representations evolve across layers.

Main question investigated:
How does a small GPT-style model learn to generate chat responses, and what do hidden-state and attention analyses reveal about its behavior?

Main findings (short):
- Showed that generation quality stayed limited: outputs were often vague, repetitive, or incoherent across temperature settings.  ￼

- Found that internal representations were built progressively across layers, with the strongest updates near the first and final stages of the network.  ￼

- Logit lens and attention analysis suggested that meaningful predictions emerged mainly in the last layers, while attention relied mostly on local context and a few important earlier tokens.

## Setup Instructions
1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train a model (example):

```bash
python train.py --output_dir runs/chatbot --run_name first_real_ddp_run
```

4. Run the web demo:

```bash
python app.py
```

5. Run analysis tools (examples):

```bash
python analyze.py --mode generate --prompt "What is overfitting?" --temperature 1.0
python analyze.py --mode hidden_norms --prompt "What is overfitting?" --save
python analyze.py --mode token_evolution --prompt "What is overfitting?" --token_index 2 --save
python analyze.py --mode top5_next --prompt "What is overfitting?" --save
python analyze.py --mode logit_lens --prompt "What is overfitting?" --save
python analyze.py --mode attention_map --prompt "What is overfitting?" --layer_index -1 --save
```

Note:
analyze.py currently loads from runs/chatbot/first_real_ddp_run by default (constant RUN_DIR in the script). If your checkpoints are in a different run folder, update that path in analyze.py.

## Results
- Full write-up: [report.pdf](report.pdf)
- Training metrics and run config: [runs/chatbot/Final model](runs/chatbot/Final%20model)
- Generated analysis figures: [runs/chatbot/Final model/figures](runs/chatbot/Final%20model/figures)

