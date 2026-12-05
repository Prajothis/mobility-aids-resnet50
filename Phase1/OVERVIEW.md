# AI-assisted analysis

### Error Analysis

The AI-assisted work for error analysis is documented in:

`AI-Pair/02_phase1_error_analysis_k51822097.ipynb`

The notebook investigates where the model makes mistakes and explores possible patterns and factors associated with incorrect predictions.

The main investigations include:

- **Error Analysis:** Inspecting false positives and false negatives using image galleries.
- **Temporal Prediction Behaviour:** Investigating how predictions change across nearby video frames and whether errors occur in clusters.
- **Category-Specific Errors:** Comparing false-negative rates across mobility-aid categories, with particular attention to crutches.
- **Image Quality:** Comparing sharpness, brightness and contrast between correctly and incorrectly classified crutches images.

The notebook contains the full experiments, additional visualizations and detailed findings.

**Main Visualization:** The interactive temporal prediction visualization, which allows users to explore prediction changes over time and inspect neighbouring frames, is available in:

`Visualizations/TemporalPredictionPath.ipynb`


### Robustness Analysis

The AI-assisted work for model evaluation and robustness testing is
documented in `AI-Pair/03_phase1_robustness_analysis_k12545103.ipynb`.

The robustness of the model was tested by using three different perturbations:

- Increased brightness
- Gaussian noise
- Gaussian blur

For each test image, the original version and also three perturbed versions were evaluated. The original images are the reference condition. 

**Main Visualization**: The robustness visualizations investigate how the
model's predictions change under the three perturbations. The main
figure shows three consecutive frames of a single video sequence in all
four conditions, together with the model's prediction for each one. It
shows that a perturbation does not change an isolated prediction: within
a sequence, neighbouring frames can change their prediction together.

The visualizations are available in:

Visualizations/RobustnessVisualizations_k12545103.ipynb

| Figure | Shows |
|---|---|
| robustness_sequence_trio.png | Three consecutive frames in all four conditions |
| robustness_accuracy_by_condition.png | Accuracy per perturbation |
| robustness_error_types.png | False negatives and false positives per condition |
| robustness_agreement_matrix.png | Agreement between the four conditions |
| robustness_confidence_distribution.png | Confidence per condition |
| robustness_individual_cases.png | Individual cases behind the error counts |

To reproduce the evaluation and robustness test, ensure that the
following files and folders are available:

- `data/test.csv`
- `models/best_resnet18.pth`
- `Images_RGB/`
- `Annotations_RGB/`
- `src/`

Run the notebook cells from top to bottom. 

# Human only analysis

## Error Analysis & Diagnostics

The human pair contribution focuses on detailed error diagnosis, spatial sensitivity testing, and chromatic channel dependence testing. All corresponding code, reports, and figures are located in the `Human-Only-Pair/` folder:

- **`Human-Only-Pair/model_error_analysis_report.md`**: Comprehensive technical report detailing baseline error clustering, class imbalance deficit (Class 0 recall = 0.51), spatial masking analysis, and full-dataset color inversion results.
- **`Human-Only-Pair/human_inference.ipynb`**: Experimental notebook implementing ROI bounding box cropping, dual-mode masking (Type 1 foreground & Type 2 background), and RGB color inversion ($I_{\text{inverted}} = 255 - I$).
- **`Human-Only-Pair/Figures/`**: Generated confusion matrices, color inversion evaluation plots, and qualitative failure sample figures.

### Summary of Human Pair Findings
1. **Class Imbalance Deficit:** High top-line baseline accuracy ($95.39\%$) masks a critical minority class failure, where **Class 0 (No Aid)** recall is only $0.51$.
2. **Spatial Context Dependency:** Background masking (Type 2) severely degraded performance, while foreground masking (Type 1) showed the model remained falsely confident in predicting mobility aids based on corridor background clutter alone.
3. **Chromatic Prior Shortcut:** Inverting RGB color channels across all 1,952 test images caused top-line accuracy to collapse by $49.64\%$ down to $45.75\%$, proving heavy model reliance on color/brightness priors over structural geometry.
