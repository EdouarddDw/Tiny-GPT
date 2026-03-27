# Title

**Name:** Your name  
**Student number:** Your student number

## Introduction / Task
Briefly define the task and research question.

---
## Model
Describe the model mathematically and architecturally. Include:
- equations,
- a diagram or computational graph,
- key structural details,
- and an explicit explanation of why this model fits the structure of the data.

---
## Experiments
Describe:
- what was tested,
- what was varied,
- what was measured,
- and why.

---
## Results and Analysis
Present the most relevant results and explain what they show.

A practical recommendation:
- only include the most relevant rows or aggregated results in the report
- use Markdown tables for small summary tables
- keep larger CSV files in `outputs/`, and refer to them from the report using a Markdown link, for example: [Full results table](outputs/results.csv)

---
## Reflection and Conclusions
Summarize what was learned. Discuss limitations, possible failure modes, and open questions.

---

## Markdown / LaTeX basics

### Equation
Inline equation: `$y = Wx + b$`

Displayed equation:

```latex
\[
h_t = \tanh(W_{hh} h_{t-1} + W_{xh} x_t + b_h)
\]
```
Figures:

![Model architecture](outputs/model_diagram.png)

*Figure 1. Example architecture diagram.*

Tables:
| Experiment | Layers | Hidden dim | Validation loss |
|-----------|--------|------------|-----------------|
| A         | 2      | 64         | 0.82            |
| B         | 3      | 64         | 0.76            |

### Table from CSV
A simple way to convert a CSV file to a Markdown table is:

```python
import pandas as pd
df = pd.read_csv("outputs/results.csv")
print(df.to_markdown(index=False))
```

Two notes:

- standard GitHub `README.md` rendering does **not** support LaTeX equations reliably everywhere,
- but if they use `report.md` locally or convert it later, the syntax is still useful.

So if you want to be extra safe, you could add one short note like:

```markdown
> Note: equation rendering may depend on the Markdown viewer you use.