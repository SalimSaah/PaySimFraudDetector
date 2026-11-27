"""
graph_etl.py
Transformación vectorizada de datos tabulares relacionales a tensores topológicos PyG.
"""
import time
import torch
import pandas as pd
import numpy as np
from torch_geometric.data import Data
from pathlib import Path

class PaySimGraphBuilder:
    def __init__(self, raw_path: Path):
        """Inicializa el constructor y valida la existencia de los datos crudos."""
        self.raw_path = raw_path
        if not self.raw_path.exists():
            raise FileNotFoundError(f"Error I/O: El dataset no existe en {self.raw_path}")

    def extract_and_transform(self) -> Data:
        """
        Ejecuta el pipeline ETL:
        1. Extracción restringida (solo columnas vitales).
        2. Mapeo de identidad (ID alfanumérico -> Índice Tensor).
        3. Construcción del formato disperso COO.
        """
        print(f"[{time.strftime('%X')}] Ingiriendo datos tabulares...")
        
        # Extracción selectiva para minimizar la huella en memoria (RAM)
        df = pd.read_csv(self.raw_path, usecols=[
            'type', 'amount', 'nameOrig', 'nameDest', 'isFraud'
        ])
        
        n_filas = len(df)
        print(f"[{time.strftime('%X')}] Vectorizando matriz de adyacencia ({n_filas} transacciones)...")
        
        # OPTIMIZACIÓN C-LEVEL: Concatenar origenes y destinos para extraer nodos únicos globalmente.
        # factorize() asigna un entero único a cada categoría a velocidad de memoria caché.
        nodos_raw = pd.concat([df['nameOrig'], df['nameDest']])
        nodos_mapeados, ids_unicos = pd.factorize(nodos_raw)
        
        # Recuperar las columnas dividiendo el array concatenado por la mitad exacta
        origenes_idx = nodos_mapeados[:n_filas]
        destinos_idx = nodos_mapeados[n_filas:]
        
        # Construcción de Matriz COO (Coordinate Format) [2, E]
        edge_index = torch.tensor(
            np.vstack((origenes_idx, destinos_idx)), 
            dtype=torch.long
        )
        
        print(f"[{time.strftime('%X')}] Procesando cinemática de aristas (Monto, Tipo)...")
        tipo_transaccion, _ = pd.factorize(df['type'])
        montos = df['amount'].values
        
        # Estabilidad numérica: Estandarización Z-score de los montos
        montos_norm = (montos - np.mean(montos)) / (np.std(montos) + 1e-8)
        
        edge_attr = torch.tensor(
            np.column_stack((montos_norm, tipo_transaccion)), 
            dtype=torch.float
        )
        
        print(f"[{time.strftime('%X')}] Asignando hiperplano de supervisión (Fraude)...")
        y = torch.tensor(df['isFraud'].values, dtype=torch.float).view(-1, 1)
        
        # Empaquetado de la topología en PyTorch Geometric

        # Guardar el tensor temporal junto al grafo
        step_tensor = torch.tensor(self.df['step'].values, dtype=torch.int32)

        grafo = Data(
            edge_index=edge_index, 
            edge_attr=edge_attr, 
            y=y,
            num_nodes=len(ids_unicos),
            step=step_tensor
        )
        
        print(f"[{time.strftime('%X')}] Grafo exitoso: {grafo.num_nodes:,} Nodos | {grafo.num_edges:,} Aristas")
        return grafo

    def save_graph(self, data: Data, out_path: Path):
        """Serializa el grafo topológico al Data Lake eficientemente."""
        print(f"[{time.strftime('%X')}] Persistiendo tensores en Data Lake...")
        torch.save(data, out_path)
        print(f"[{time.strftime('%X')}] Objeto binario guardado en {out_path}")