"""check_imports.py -- try every compiled library the project needs and report which are blocked."""
import importlib

CHECKS = {
    "Part C: KMeans": "sklearn.cluster",
    "Part C: silhouette_score": "sklearn.metrics",
    "Part C: Ridge / Lasso / LinearRegression": "sklearn.linear_model",
    "Part C: GridSearchCV": "sklearn.model_selection",
    "Part D: chromadb": "chromadb",
    "Part D: onnxruntime (Chroma's built-in embeddings)": "onnxruntime",
    "Part D: torch": "torch",
    "Part D: sentence_transformers": "sentence_transformers",
    "Part D: pydantic": "pydantic",
    "Part D: langchain_core": "langchain_core",
}

for label, module in CHECKS.items():
    try:
        importlib.import_module(module)
        print(f"OK       {label}")
    except Exception as err:                       # DLL blocks show up as ImportError
        print(f"BLOCKED  {label}  ->  {str(err)[:90]}")