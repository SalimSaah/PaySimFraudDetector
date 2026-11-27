# PaySim-GNN: Topological Fraud & AML Detection Engine

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch_Geometric-2.4%2B-3C2179?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch-geometric.readthedocs.io/en/latest/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

Motor inductivo de detección de fraude transaccional y redes de lavado de activos (AML) a gran escala sobre el dataset sintético **PaySim** (>6.3 millones de transferencias). 

El sistema abandona el paradigma tabular estático para formular el problema como **Clasificación de Aristas en Grafos Dirigidos** ($G = (V, E)$), integrando convoluciones espaciales de paso de mensajes (**GraphSAGE**) con decodificadores densos de arista y salvaguardas de partición cronológica.

---

## 📌 Decisiones Arquitectónicas Clave

* **Modelado Topológico Relacional:** Las cuentas bancarias se proyectan como nodos ($V$) y las transferencias como aristas dirigidas ($E$). Esto permite capturar patrones de estratificación (*layering*), dispersión (*fan-out*) y consolidación (*fan-in*) ciegos para clasificadores tabulares tradicionales.
* **Cómputo Híbrido Libre de Cuellos de Botella C++:** Para evadir la inestabilidad de compilación de extensiones externas (`pyg-lib`, `torch-sparse`), el pipeline utiliza `DataLoader` nativo vectorizado sobre índices de adyacencia en GPU, manteniendo las tablas de embeddings de alta dimensionalidad indexadas eficientemente.
* **Partición Temporal Estricta (Zero Look-Ahead Bias):** División cronológica 80% Train / 20% Test (1,272,524 aristas en Test). La evaluación evalúa transacciones que ocurren estrictamente en ventanas temporales futuras.
* **Espacio de Optimización Asimétrico:** Debido a la prevalencia extrema de fraude (~0.13%), se descarta la métrica de Accuracy. La función de pérdida penaliza falsos negativos mediante `BCEWithLogitsLoss` con `pos_weight` calibrado térmicamente, optimizando el área bajo la curva de Precision-Recall (**PR-AUC**).

---

## 🏗️ Especificación de la Red Neuronal

```text
[Node Origen: Emb(64)] ──┐
                         ├── SAGEConv1(64->64) ── ReLU ── SAGEConv2(64->64) ── h_orig (64) ┐
[Grafo / edge_index]   ──┘                                                                  │
                                                                                            ├── Concat (130-d) ── MLP Decoder ── Logit Escalar
[Node Destino: Emb(64)] ─┐                                                                  │     (Linear -> BN -> ReLU -> Dropout -> Linear)
                         ├── SAGEConv1(64->64) ── ReLU ── SAGEConv2(64->64) ── h_dest (64) ┘
[Grafo / edge_index]   ──┘                                                                  │
                                                                                            │
[Edge Features (Monto Z-score, Tipo One-Hot, Discrepancias Contables)] ─────────────────────┘
```
## 📊 Trade-Off Operativo en Producción (Dos Tiers)

El sistema cuenta con dos checkpoints optimizados para distintas políticas de riesgo institucional sobre el 20% de transacciones de prueba no vistas:

| Dimensión Operativa | Tier A: Balanceado (`paysim_sage_1625_balanced.pth`) | Tier B: Alta Cobertura (`paysim_sage_2088_agressive.pth`) |
| :--- | :---: | :---: |
| **Métrica PR-AUC Real (Test Ciego)** | **0.1625** | **0.2088** |
| **Técnica de Optimización** | *Parameter Groups* (`LR_emb=1e-4`, `LR_gnn=1e-3`) | Paso Dinámico Acelerado (`LR=3e-3`) |
| **Recall en Test (Corte 0.50)** | **42.67%** (1,815 / 4,254 fraudes) | **63.42%** (2,698 / 4,254 fraudes) |
| **Alertas Disparadas en Test** | 43,766 (3.44% del tráfico) | 87,539 (6.87% del tráfico) |
| **Precisión de Cola (Corte 0.50)** | **4.15%** (12.5x sobre el azar) | **3.08%** (9.3x sobre el azar) |
| **Caso de Uso Bancario** | **Auditoría Manual AML:** Capacidad humana acotada; reduce falsos positivos a la mitad. | **Fricción Automatizada:** Reglas core (solicitud obligatoria de biometría o retención 2FA). |

*(La tasa base de fraude en el Test Set es del 0.33%; un PR-AUC de 0.2088 rinde más de 60 veces superior a la aleatoriedad pura).*

---

## 📁 Estructura del Repositorio

```text
ml_bancario_fraude/
├── data/
│   ├── raw/                 # PS_20174392719_1491204439457_log.csv
│   └── processed/           # paysim_graph.pt (Grafo PyG persistido)
├── models/
│   └── checkpoints/         # Pesos óptimos (.pth)
├── logs/                    # training_history.json, curvas PR y CSVs de alertas
├── src/
│   ├── config.py            # Rutas pathlib, constantes de hardware y dimensiones
│   ├── data/
│   │   └── graph_etl.py     # Pipeline ETL vectorizado (Pandas -> PyG Data COO)
│   ├── models/
│   │   └── gcn_net.py       # Arquitectura PyTorch (PaySimFraudDetector)
│   ├── training/
│   │   └── trainer.py       # Orquestador con Parameter Groups, Scheduler y Early Stopping
│   └── inference/
│       └── predictor.py     # Motor determinista batch para scoring de riesgo continuo
├── pipeline.ipynb           # Notebook orquestador de ejecución extremo a extremo
├── requirements.txt         # Dependencias reproducibles
└── README.md
```
## 🚀 Guía de Reproducción Rápida


### 1. Clonar entorno e instalar dependencias
```bash
git clone https://github.com/tu-usuario/ml_bancario_fraude.git
cd ml_bancario_fraude
pip install -r requirements.txt
```

### 2. Configurar Data Lake
Asegurarse de definir la ruta base en `src/config.py` y colocar el archivo crudo de PaySim en `data/raw/`.

### 3. Ejecutar Pipeline
Abrir y ejecutar secuencialmente las celdas en `pipeline.ipynb`:
1. **ETL Vectorizado:** Transforma 6.3M de filas a tensores dispersos en memoria sin exceder 12 GB RAM.
2. **Entrenamiento:** Entrena con grupos de parámetros desacoplados y detención temprana.
3. **Inferencia & Scoring:** Genera el archivo `logs/alertas_fraude_prioritarias.csv` con probabilidades de fraude $[0, 1]$ para auditoría.

