# Arabic Handwritten Digit Recognition

A Streamlit application that segments handwritten digits from an uploaded image
and classifies each segment with the existing CustomCNN checkpoint.

## Run locally

From the project root, install the dependencies and start Streamlit:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app loads `CNN/phase2_best_weights.pt` directly. Keep that existing file at
the same relative path. The model is loaded safely on CPU and cached for the
session. No training or dataset files are needed.

Supported uploads are PNG, JPG, and JPEG. Digits are ordered left-to-right by
default; use the checkbox to reverse that order. Confidence is the maximum
softmax probability for the predicted class, not a calibrated guarantee.

The segmentation steps and CustomCNN architecture follow the inference code in
`CNN/(2) Arabic_Digits_Hyperparameter_Search.ipynb`.
