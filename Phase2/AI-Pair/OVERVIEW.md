# AI Pair – Phase 2

## 1. Project Overview

This folder contains the AI Pair analysis conducted as part of Phase 2 of the Vis4AI project.

The main objective is to investigate the behaviour of the trained mobility-aid classification model using different analytical experiments and visualisations, with Generative AI (GenAI) as an active part of the analysis process.

## 2. Notebook

### `ai_pair_analysis.ipynb`

This notebook contains the complete analysis and experiments, including:

- Baseline model evaluation.
- Confusion matrix analysis.
- Prediction confidence distribution.
- Peripheral context sensitivity analysis.
- Model accuracy based on the number of objects.
- Temporal prediction stability across sequences.
- Colour dependency analysis using different image transformations.

Generative AI was used to support analytical planning, visualisation development, code implementation and interpretation of results. The generated suggestions and code were reviewed during the analysis.

## 3. Visualizations

The `Visualisation/` folder contains the graphs generated from the notebook experiments:

- `confusion_matrix.png`
- `confidence_distribution.png`
- `peripheral_context_sensitivity.png`
- `accuracy_by_object_count.png`
- `accuracy_by_sequence.png`
- `colour_comparison.png`

These visualisations help examine model performance, prediction confidence, context sensitivity, temporal behaviour and colour dependency.

## 4. Results

The `results/` folder contains the CSV files generated during the experiments.

These include:

- Baseline predictions.
- Predictions under grayscale conditions.
- Predictions under different saturation conditions.
- Predictions under hue-shifted conditions.
- Original colour-condition predictions.

  The CSV files contain prediction-level outputs that support the comparison and analysis of the different experimental conditions.

## 5. Execution

To reproduce the analysis:

1. Open `ai_pair_analysis.ipynb`.
2. Ensure the required dataset, trained model and Python dependencies are available.
3. Update the project paths if necessary.
4. Execute the notebook cells in order.

The notebook generates the experiment results and visualisations.

