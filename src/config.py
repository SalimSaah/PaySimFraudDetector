"""
config.py
Configuración centralizada, parámetros topológicos y cerco lógico del Data Lake.
"""
from pathlib import Path
import torch

# --- 1. INFRAESTRUCTURA Y CERCO LÓGICO ---
# Se asume que Colab ya ejecutó: drive.mount('/content/drive')
LAKE_BASE = Path('/content/drive/MyDrive/ml_projects/ml_bancario_fraude')

PATHS = {
    "raw": LAKE_BASE / "data" / "raw",
    "processed": LAKE_BASE / "data" / "processed",
    "models": LAKE_BASE / "models" / "checkpoints",
    "logs": LAKE_BASE / "logs",
}

# --- 2. ARCHIVOS ESPECÍFICOS ---
# Asegurarse de que el CSV descargado tenga este nombre exacto en el Drive
RAW_DATA_FILE = PATHS["raw"] / "PS_20174392719_1491204439457_log.csv"
PROCESSED_GRAPH_FILE = PATHS["processed"] / "paysim_graph.pt"

# --- 3. HIPERPARÁMETROS DEL GRAFO (TOPOLOGÍA) ---
BATCH_SIZE = 8192
HIDDEN_DIM = 64
NUM_NEIGHBORS = [15, 10]  # Submuestreo cinemático (Capa 1, Capa 2)

# --- 4. HIPERPARÁMETROS DE APRENDIZAJE ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
LEARNING_RATE = 0.003
WEIGHT_DECAY = 1e-3

# Validar y construir la topología del disco en tiempo de importación
for path in PATHS.values():
    path.mkdir(parents=True, exist_ok=True)