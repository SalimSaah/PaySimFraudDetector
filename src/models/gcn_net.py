"""
gcn_net.py
Arquitectura de Red Neuronal de Grafos (GraphSAGE) con gestión híbrida CPU-GPU
para clasificación de transacciones a gran escala.
"""
import torch
import torch.nn.functional as F
from torch.nn import Module, Embedding, Linear, Sequential, ReLU, BatchNorm1d, Dropout
from torch_geometric.nn import SAGEConv

class PaySimFraudDetector(Module):
    def __init__(self, num_nodes: int, node_emb_dim: int, edge_in_dim: int, hidden_dim: int):
        super().__init__()
        
        # 1. Matriz masiva de embeddings: se mantendrá en CPU para proteger la VRAM
        self.node_emb = Embedding(num_nodes, node_emb_dim)
        
        # 2. Operadores de Convolución Topológica (GraphSAGE)
        self.conv1 = SAGEConv(in_channels=node_emb_dim, out_channels=hidden_dim)
        self.conv2 = SAGEConv(in_channels=hidden_dim, out_channels=hidden_dim)
        
        # 3. Decodificador denso para la clasificación de aristas
        mlp_in_dim = (hidden_dim * 2) + edge_in_dim
        self.decoder = Sequential(
            Linear(mlp_in_dim, hidden_dim),
            BatchNorm1d(hidden_dim),
            ReLU(),
            Dropout(0.3),
            Linear(hidden_dim, 1)
        )

    def forward(self, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        target_device = edge_index.device
        
        # 1. Extraer los nodos únicos presentes en este lote
        nodos_necesarios = torch.unique(edge_index)
        
        # 2. Consultar el embedding en CPU y transferir únicamente esos vectores a la GPU
        indices_cpu = nodos_necesarios.to(self.node_emb.weight.device)
        emb_lote = self.node_emb(indices_cpu).to(target_device)
        
        # 3. Remapear edge_index a un espacio local contiguo [0, len(nodos_necesarios) - 1]
        mapeo_local = torch.empty(
            int(nodos_necesarios.max().item()) + 1, 
            dtype=torch.long, 
            device=target_device
        )
        mapeo_local[nodos_necesarios] = torch.arange(len(nodos_necesarios), device=target_device)
        edge_index_local = mapeo_local[edge_index]
        
        # 4. Message Passing ejecutado íntegramente en target_device (GPU)
        h = self.conv1(emb_lote, edge_index_local)
        h = F.relu(h)
        h = self.conv2(h, edge_index_local)
        h = F.relu(h)
        
        # 5. Clasificación de la arista
        h_origen = h[edge_index_local[0]]
        h_destino = h[edge_index_local[1]]
        
        edge_features = torch.cat([h_origen, h_destino, edge_attr], dim=-1)
        logits = self.decoder(edge_features)
        
        return logits.squeeze(-1)