"""
trainer.py
Orquestador de entrenamiento para el detector topológico de fraudes.
Carga de lotes 100% nativa en PyTorch (sin dependencias de pyg-lib ni torch-sparse),
mitigación de VRAM, evaluación PR-AUC vectorizada y Parameter Groups para frenar memorización.
"""
import time
import torch
from torch.nn import BCEWithLogitsLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch_geometric.data import Data
from torchmetrics.classification import BinaryAveragePrecision, BinaryConfusionMatrix
from config import DEVICE, BATCH_SIZE
from torch.optim.lr_scheduler import ReduceLROnPlateau

class PaySimTrainer:
    def __init__(self, model: torch.nn.Module, graph: Data, split_ratio: float = 0.8):
        self.device = DEVICE
        self.model = model.to(self.device)
        self.graph = graph.to('cpu')
        
        total_aristas = self.graph.edge_index.size(1)
        split_idx = int(total_aristas * split_ratio)
        
        # 1. PARTICIÓN CRONOLÓGICA ESTRICTA
        self.train_indices = torch.arange(0, split_idx)
        self.test_indices = torch.arange(split_idx, total_aristas)
        
        # Calcular pos_weight considerando solo las aristas de entrenamiento
        y_train = self.graph.y[self.train_indices]
        num_fraud_train = int((y_train == 1).sum())
        num_legit_train = int((y_train == 0).sum())
        pos_weight = torch.tensor([(num_legit_train / num_fraud_train) / 4.0], dtype=torch.float).to(self.device)
        
        self.criterion = BCEWithLogitsLoss(pos_weight=pos_weight)

        # =====================================================================
        # 2. DESACOPLAMIENTO DE TASAS DE APRENDIZAJE (PARAMETER GROUPS)
        # =====================================================================
        emb_params = list(self.model.node_emb.parameters())
        gnn_params = [p for n, p in self.model.named_parameters() if 'node_emb' not in n]

        # Embeddings: lr lento y penalización L2 agresiva para evitar memorización de IDs
        # GNN + Decoder: lr ágil y regularización moderada para aprender patrones abstractos
        self.optimizer = AdamW([
            {'params': emb_params, 'lr': 0.0001, 'weight_decay': 1e-2},
            {'params': gnn_params, 'lr': 0.0010, 'weight_decay': 1e-4}
        ])

        # 3. SCHEDULER: Reduce el LR a la mitad si el PR-AUC no mejora en 1 época
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, 
            mode='max',          # Maximizamos PR-AUC
            factor=0.5,          # Reduce al 50%
            patience=1           # Espera 1 época sin mejora antes de recortar
        )
        
        self.pr_auc = BinaryAveragePrecision().to(self.device)
        self.conf_matrix = BinaryConfusionMatrix().to(self.device)

        self.batch_size = BATCH_SIZE
        
        # Loader de entrenamiento (con shuffle en Train)
        self.train_loader = DataLoader(
            self.train_indices,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        # Loader de evaluación ciega (sobre datos futuros del Test)
        self.test_loader = DataLoader(
            self.test_indices,
            batch_size=self.batch_size,
            shuffle=False
        )

    def step_scheduler(self, metric: float):
        """Avanza el planificador adaptativo y muestra el ajuste en ambos grupos."""
        lr_emb_antes = self.optimizer.param_groups[0]['lr']
        lr_gnn_antes = self.optimizer.param_groups[1]['lr']
        
        self.scheduler.step(metric)
        
        lr_emb_despues = self.optimizer.param_groups[0]['lr']
        lr_gnn_despues = self.optimizer.param_groups[1]['lr']
        
        if lr_gnn_despues < lr_gnn_antes:
            print(f"Reducción LR adaptativa: GNN {lr_gnn_antes:.6f} -> {lr_gnn_despues:.6f} | Emb {lr_emb_antes:.6f} -> {lr_emb_despues:.6f}", flush=True)

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        start_time = time.time()
        
        for batch_idx, batch_edge_ids in enumerate(self.train_loader):
            edge_index_batch = self.graph.edge_index[:, batch_edge_ids].to(self.device)
            edge_attr_batch = self.graph.edge_attr[batch_edge_ids].to(self.device)
            y_batch = self.graph.y[batch_edge_ids].to(self.device).squeeze().float()
            
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(edge_index=edge_index_batch, edge_attr=edge_attr_batch)
            loss = self.criterion(logits, y_batch)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            
            if batch_idx % 50 == 0:
                print(f"Época {epoch} | Lote {batch_idx:04d}/{len(self.train_loader)} | Batch Loss: {loss.item():.4f}", flush=True)
            
        avg_loss = total_loss / len(self.train_loader)
        tiempo = time.time() - start_time
        print(f" Época {epoch} Finalizada ({tiempo:.1f}s) | Avg Train Loss: {avg_loss:.4f}", flush=True)
        return avg_loss

    @torch.no_grad()
    def evaluate(self) -> dict:
        self.model.eval()
        self.pr_auc.reset()
        self.conf_matrix.reset()
        
        print("Evaluando a ciegas sobre transacciones futuras (Test Set)...", flush=True)
        total_loss = 0.0
        
        for batch_edge_ids in self.test_loader:
            edge_index_batch = self.graph.edge_index[:, batch_edge_ids].to(self.device)
            edge_attr_batch = self.graph.edge_attr[batch_edge_ids].to(self.device)
            y_batch = self.graph.y[batch_edge_ids].to(self.device).squeeze().float()
            
            logits = self.model(edge_index=edge_index_batch, edge_attr=edge_attr_batch)
            loss = self.criterion(logits, y_batch)
            total_loss += loss.item()
            
            probs = torch.sigmoid(logits)
            self.pr_auc.update(probs, y_batch.long())
            self.conf_matrix.update(probs, y_batch.long())
            
        score = self.pr_auc.compute().item()
        avg_loss = total_loss / len(self.test_loader)
        cm = self.conf_matrix.compute().cpu().numpy().tolist()
        
        print("-" * 50, flush=True)
        print("Evaluación en Test a Ciegas:", flush=True)
        print(f"Avg Test Loss: {avg_loss:.4f}", flush=True)
        print(f"PR-AUC Real: {score:.4f}", flush=True)
        print(f"Matriz de Confusión:\n{self.conf_matrix.compute().cpu().numpy()}", flush=True)
        print("-" * 50, flush=True)
        
        return {"eval_loss": avg_loss, "pr_auc": score, "confusion_matrix": cm}