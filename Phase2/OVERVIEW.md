# AI-assisted analysis

# Human only analysis

### Grad-Cam

The human only work for Grad-CAM analysis is documented in:

`Human-Only_pair/04_phase2_grad_cam_k51822097.ipynb`

The notebook uses Grad-CAM to investigate which image regions are associated with the model's predictions and how these regions change across neighbouring video frames.

The main investigations include:
- Visualising Model Attention: Generating Grad-CAM heatmaps to identify image regions that contribute to the model's class predictions.
- Temporal Comparison: Comparing heatmaps from previous, selected and next frames to investigate changes in the model's highlighted regions.
- Correct and Incorrect Predictions: Examining true positives, false positives and false negatives to identify patterns in the highlighted regions.
- Background Dependency: Investigating whether the model highlights mobility aids or also relies on surrounding environmental information.

The notebook contains the full experiments, additional visualizations and detailed findings.

**Main Visualization**: The interactive Temporal Prediction Path was extended to display Grad-CAM heatmaps for selected frames and their neighbouring frames. This allows users to compare the original images, model predictions and highlighted regions over time.

The visualization is available in: `Visualizations/TemporalPredictionWithGradCam.ipynb`


### Representation Analysis

The human only work for the representation analysis is documented in:

`Human-Only_pair/04_phase2_representation_analysis_k12545103.ipynb`

The notebook investigates how the test images are organised in the model's learned representation and whether this organisation differs for images whose prediction changes under increased brightness.

The main investigations include:
- Extracting Learned Representations: Extracting the 512-dimensional activation before the classification head of the ResNet-18 for every test image, once for the original and once for the brightened version.
- Error Groups from Phase I: Assigning each image to one of four groups based on its outcome in the original condition and under increased brightness.
- Representation Space: Projecting the embeddings onto two dimensions with t-SNE to examine whether the error groups form separate regions.
- Neighbourhood Analysis: Measuring the share of correctly classified nearest neighbours in the full 512-dimensional feature space for each error group.

The notebook contains the full experiments, additional visualizations and detailed findings.

**Main Visualization**: The representation visualizations show how the test images are positioned in the learned representation space and how the neighbourhood composition differs between the error groups.

The visualization is available in: `Visualizations/RepresentationVisualizations_k12545103.ipynb`

