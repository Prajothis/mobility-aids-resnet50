# Mobility Aid Recognition – The Deadliners

## Project Overview

The project focuses on recognizing mobility aids in images using deep learning and investigating the model's performance and behaviour.

### Phase I

Phase I focused on fine-tuning a ResNet-18 model for binary mobility-aid classification and investigating its predictions, errors and robustness.

Two different approaches were used:

- **AI-Assisted Pair:** Experiments and investigations carried out with the support of Generative AI.
- **Human-Only Pair:** Experiments and investigations carried out without Generative AI assistance.

### Results and Structure

The work from Phase I is organized into the following folders:

- **`Phase1/AI-Pair/`** – Experiments, notebooks and findings from the AI-assisted approach.
- **`Phase1/Human-Only-Pair/`** – Experiments, notebooks and findings from the human-only approach.
- **`Phase1/Visualizations/`** – Main visualizations presenting important results and insights from both approaches.
- **`Phase1/OVERVIEW.md`** – Overview of the Phase I experiments, methods and main findings from both approaches, with links to the corresponding notebooks, reports and visualizations.


### Phase II – AI4Vis: What Did the Model Learn?

Phase II focuses on understanding why the model behaves the way it does. Building on the findings from Phase I, we investigate which visual features influence the model's predictions and decisions.

The investigation builds on three observations from Phase I:

- **Changing Predictions:** Why does the model sometimes make different predictions for visually similar consecutive frames?
- **Background Dependency:** Does the model rely on the mobility aid itself or on background elements and surrounding objects?
- **Colour Dependency:** How do colour and brightness influence the model's learned representations and predictions?

- **AI-Assisted Pair:** Uses Generative AI as an active part of the investigation.
- **Human-Only Pair:** Conducts the investigation without Generative AI assistance.

### Results and Structure

The work from Phase II is organized into the following folders:

- **`Phase2/AI-Pair/`** – Experiments, notebooks and findings from the AI-assisted approach.
- **`Phase2/Human-Only-Pair/`** – Experiments, notebooks and findings from the human-only approach.
- **`Phase2/Visualizations/`** – Main visualizations illustrating the model's learned features, representations and decision-making processes.
- **`Phase2/OVERVIEW.md`** – Overview of the Phase II experiments, methods and main findings from both approaches, with links to the corresponding notebooks, reports and visualizations.

## Environment Setup

The required Python dependencies are listed in `environment.yml`.

To create the Conda environment, run:

    conda env create -f environment.yml



## Dataset Setup

### Dataset Source

This project uses the **Freiburg Mobility Aids Dataset**.

The dataset consists of two main components:

- **RGB images:** Images of people and mobility-aid-related objects.
- **Annotations:** YAML files containing annotated object categories and bounding-box coordinates.

The annotations include categories such as:

- `person`
- `wheelchair`
- `walking_frame`
- `crutches`
- `push_wheelchair`

The original dataset contains 17,079 RGB images and 15,278 annotation files.

**Dataset download:** [Mobility Aids](http://mobility-aids.informatik.uni-freiburg.de/)

### Downloading and Setting Up the Dataset Locally

The original images and annotations are not included in this GitHub repository. They must be downloaded separately.

1. Download the Freiburg Mobility Aids Dataset from its original source.
2. Extract the downloaded dataset.
3. Locate the `Images_RGB` and `Annotations_RGB` folders.
4. Place both folders directly in the root directory of this repository.

The project directory should then look like this:

```text
Mobility-Aid-Classification/
│
├── Images_RGB/
│   ├── seq_....png
│   └── ...
│
├── Annotations_RGB/
│   ├── seq_....yml
│   └── ...
│
├── data/
├── models/
├── notebooks/
└── README.md
```

The folder names must match exactly because the data preparation notebook expects these directory names.

**Note:** `Images_RGB/` and `Annotations_RGB/` are excluded from Git through `.gitignore`. They remain available locally but are not uploaded to GitHub.


# Model Fine-Tuning

## Starting Phase I: Loading the Trained Model

The AI-assisted work for data preparation and model fine-tuning is documented in:

`ai-interactions/01_data_preparation_and_training_k51822097.ipynb`

After training, the best ResNet-18 checkpoint is saved to:

```text
models/best_resnet18.pth
```

The data preparation notebook also exports the dataset splits:

```text
data/
    cleaned_dataset.csv
    train.csv
    validation.csv
    test.csv
```

These files allow the same dataset splits to be reused without repeating the preprocessing and splitting process.

### Loading the Best Model Checkpoint

```python
import torch
import torch.nn as nn
import pandas as pd
from torchvision import models

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

Load the test dataset:

```python
test_df = pd.read_csv("data/test.csv")
```

Recreate the ResNet-18 architecture and load the saved checkpoint:

```python
model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    2
)

checkpoint = torch.load(
    "models/best_resnet18.pth",
    map_location=device
)

model.load_state_dict(checkpoint)
model = model.to(device)
model.eval()
```

The model is now ready for inference.

**Training Approach:** The goal was to establish a reasonable baseline model rather than achieve optimal classification performance. Training therefore focused on fine-tuning a pretrained ResNet-18 with limited optimisation. The resulting model serves as the basis for the Phase I investigation of its predictions, errors and behaviour.

## Loading the Test Dataset and Applying ImageNet Preprocessing
```python
from src import MobilityAidDataset
from src import eval_transform

import pandas as pd
from torch.utils.data import DataLoader

test_df = pd.read_csv("data/test.csv")
test_dataset = MobilityAidDataset(test_df, transform=eval_transform)

test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

```