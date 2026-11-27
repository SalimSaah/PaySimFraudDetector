"""
predictor.py
Motor de inferencia determinista para el detector GraphSAGE.
Permite evaluar transacciones masivas de PaySim sin dependencias de C++ y
asignar probabilidades continuas de riesgo [0, 1] a nivel de arista.
"""
from pathlib import Path
from typing import Union
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torch_geometric.data import Data

from config import DEVICE, HIDDEN_DIM, BATCH_SIZE
from models.gcn_net import PaySimFraudDetector


class FraudInferenceEngine:
    def __init__(self, model_path: Union[str, Path], num_nodes: int, edge_features_dim: int):
        self.device = DEVICE
        self.model_path = Path(model_path)
        
        print("Inicializando arquitectura de red en modo inferencia...", flush=True)
        self.model = PaySimFraudDetector(
            num_nodes=num_nodes,
            node_emb_dim=HIDDEN_DIM,
            edge_in_dim=edge_features_dim,
            hidden_dim=HIDDEN_DIM
        ).to(self.device)
        
        self._load_weights()
        self.model.eval()
        print("Motor de inferencia listo y estabilizado.", flush=True)

    def _load_weights(self):
        """Carga robusta tolerante a state_dict puro o checkpoint estructurado."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"No se encontró el checkpoint en: {self.model_path}")
            
        print(f"Cargando matriz de pesos desde: {self.model_path}", flush=True)
        checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            meta_auc = checkpoint.get('best_pr_auc', 'N/A')
            meta_epoch = checkpoint.get('epoch', 'N/A')
            print(f"   -> Metadatos cargados: Época {meta_epoch} | Mejor PR-AUC: {meta_auc}", flush=True)
        else:
            self.model.load_state_dict(checkpoint)

    @torch.no_grad()
    def predict_graph(self, graph_data: Data, indices: torch.Tensor = None, batch_size: int = BATCH_SIZE) -> torch.Tensor:
        """
        Escanea las aristas del grafo secuencialmente y devuelve un tensor de probabilidades [0, 1].
        
        Args:
            graph_data: Grafo de PyTorch Geometric.
            indices: Subconjunto de aristas (ej. test_indices). Si es None, evalúa todo el grafo.
            batch_size: Tamaño del lote para inferencia.
        """
        total_edges = graph_data.edge_index.size(1)
        if indices is None:
            indices = torch.arange(total_edges)
            
        print(f"Escaneando {len(indices):,} transacciones...", flush=True)
        
        # Loader secuencial sin shuffle para conservar estricta correspondencia temporal/posicional
        loader = DataLoader(indices, batch_size=batch_size, shuffle=False)
        todas_las_probabilidades = []
        
        for batch_edge_ids in loader:
            edge_index_batch = graph_data.edge_index[:, batch_edge_ids].to(self.device)
            edge_attr_batch = graph_data.edge_attr[batch_edge_ids].to(self.device)
            
            # Forward pass: emite logits escalares
            logits = self.model(edge_index=edge_index_batch, edge_attr=edge_attr_batch)
            
            # Mapeo a probabilidad [0.0, 1.0]
            probs = torch.sigmoid(logits)
            todas_las_probabilidades.append(probs.cpu())
            
        return torch.cat(todas_las_probabilidades, dim=0)

    def generate_risk_report(self, raw_csv_path: Union[str, Path], graph_data: Data, 
                             indices: torch.Tensor = None, threshold: float = 0.5) -> pd.DataFrame:
        """
        Genera el DataFrame enriquecido con probabilidades y marcas de alerta operativa.
        """
        probs = self.predict_graph(graph_data=graph_data, indices=indices)
        probs_np = probs.numpy()
        
        print(f"Leyendo registros tabulares desde: {raw_csv_path}...", flush=True)
        df_raw = pd.read_csv(raw_csv_path)
        
        if indices is not None:
            df_scored = df_raw.iloc[indices.cpu().numpy()].copy()
        else:
            df_scored = df_raw.copy()
            
        df_scored['RISK_SCORE_GNN'] = probs_np
        df_scored['IS_ALERT_FLAGGED'] = df_scored['RISK_SCORE_GNN'] >= threshold
        
        return df_scored