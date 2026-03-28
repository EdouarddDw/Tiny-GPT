[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/xqQbsNbm)
# EBC2200-Final Assignment
Final Assignment for **EBC2200 - Deep Learning for (Un)Structured Data**

The goal of this course is to help you understand how learning emerges in neural networks, so that tools like large 
language models become objects of study rather than shortcuts for your own learning.

The course focuses on the progression

```text
optimization → architecture → representations → statistical interpretation → generation
```

Your final assignment should reflect this perspective. The paper is not an accuracy competition. What matters is whether
you can define a meaningful task, specify and implement a model clearly, design and run informative experiments, and 
explain what those experiments show about learning.

## General expectations

Your repository should contain everything needed to understand, run, and evaluate your work:

- the code,
- the model definition,
- the experiments,
- the outputs,
- and the written report.

The final submission should show a coherent investigation, not just a collection of scripts.

A useful way to think about the workflow is:

1. - define the task,
2. - define the model,
3. - implement the model and training setup,
4. - define and implement the experiments,
5. - evaluate the experiments,
6. - interpret the results and write conclusions.

Writing should happen throughout the process, not only at the end.

## Recommended repo structure

A typical structure is:

```text
EBC2220-FA/
│
├── data.py
├── models.py
├── utils.py
├── train.py
├── analyze.py
│
├── data/
├── checkpoints/
├── outputs/
│
├── report.md
│
├── requirements.txt
│
└── README.md
```

#### File roles

- `data.py` - data loading and preprocessing 
- `models.py` - model definitions 
- `utils.py` - small helper functions
- `train.py` - training code
- `analyze.py` - analysis, visualizations, and interpretation
- `data/` - data files (e.g. raw text, tokenized data, vocabularies). Include a small sample for testing, and 
instructions to download the full dataset if needed
- `checkpoints/` - saved model weights
- `outputs/` - plots, generated text samples
- `report.md` - equations, analysis discussion, reflections
- `requirements.txt` - minimal dependencies
- `README.md` - This file (should be replaced with a project-specific README)

### Minimal `README` Structure

The final project `README.md` should briefly include:
- **Project Title**: A concise title for your project.
- **Description**: a short summary of the task, the question investigated, and the main findings.
- **Setup Instructions**: how to install dependencies and run the code.
- **Results**: a short summary of the main results, with links to detailed analysis in [`report.md`](report.md) or `outputs/`.

The `README.md` should help a reader quickly understand what the project is about and how to run it.

### [`report.md`](report.md) structure

The file [`report.md`](report.md) (or equivalent) is the core written component of the final assignment. It should present the investigation clearly 
and concisely.

A typical structure is:

- **Introduction / Task**: 
Define the task and research question briefly and clearly.
- **Model**:  
  Describe the model mathematically and architecturally. Include equations, a diagram or computational graph, and the 
most important structural details. The paper should also explain explicitly why this model is appropriate for 
the structure of the data, for example sequential structure in text or spatial structure in images.
 - **Experiments**:
Describe what was tested, what was varied, what was measured, and why. Limit the number of experiments to 3-4 focused 
ones that directly address the research question/hypothesis. Each experiment should be designed to isolate a specific factor or mechanism.
 - **Results and Analysis**:
Present the most relevant results and explain what they show.
 - **Reflection and Conclusions**:
Summarize what was learned, discuss limitations, and identify possible failure modes or open questions.

The purpose of [`report.md`](report.md) is not to be long. It should be focused, technically clear, and centered on understanding 
how and why the model behaves as it does.

### Working on GitHub

This repository should also document how your investigation developed over time. GitHub is not only a place to store files, but also a record of your workflow.

#### Commit Policy (Important)

Commits should reflect scientific steps, not random edits.

Each commit should correspond to:
- a subquestion,
- a controlled experiment,
- or a meaningful architectural modification.

Rules:
- Commit regularly, after completing a logical step.
- Each commit should represent one meaningful step.
- Keep commit messages short and precise.
- Do not use vague messages such as `update`, `fix`, or `changes`.
- **As much as possible, try to limit each commit to one file.**

#### Good commit message examples

- `add baseline cnn model`
- `implement gradient norm tracking`
- `analyze latent space interpolation`
- `test deeper network with he initialization`
- `document failure cases in readme`

#### Poor commit message examples

- `update`
- `stuff`
- `changes`
- `fix code`
- `new version`

## Use of Generative AI Tools

The goal of this course is to understand how learning emerges in neural networks. Students are evaluated on their own 
reasoning, experiments, and code.

For this reason, the use of generative AI is discouraged in the core components of the work, especially data loading, 
model definition, training loops, experimental design and main writing. 
Limited use for supporting tasks, such as improving figures or formatting outputs, may be acceptable, provided that the 
student can fully explain and justify the result.

Use of code developed in Sessions 2B, 3B, 4B, 5B, and 6B is acceptable, provided that the student understands it fully 
and can explain how it was adapted for the final assignment.

All submitted work must reflect genuine understanding and ownership. Inability to explain the implementation, 
experiments, or conclusions will negatively affect the evaluation.