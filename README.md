# Información espectral en GNN para clasificación de grafos

[Español](#español) · [English](#english)

---

## Español

### Qué problema resuelve

En la clasificación de grafos hay que asignar una etiqueta a cada grafo completo: si una molécula es mutagénica, a qué clase pertenece una enzima, de qué comunidad es un hilo de Reddit… Las GNN de paso de mensajes (GCN, GIN) solo «ven» a los vecinos de cada nodo, así que les cuesta captar la posición estructural de un nodo dentro del grafo.

Este proyecto estudia **si añadir información espectral del grafo como *positional encoding* (PE) mejora la clasificación**. La información espectral son los primeros `k` autovectores del Laplaciano normalizado. El estudio se hace sobre cinco *benchmarks* de TUDataset.

### Datos

Los cinco conjuntos de [TUDataset](https://chrsmrrs.github.io/datasets/) se descargan automáticamente con PyTorch Geometric en `data/TUDataset/` (carpeta excluida del repositorio).

| Dataset | Grafos | Clases | Atributos de nodo | Dominio |
|---|---:|---:|---:|---|
| MUTAG | 188 | 2 (125 / 63) | 7 | Moléculas |
| PROTEINS | 1113 | 2 (663 / 450) | 3 | Proteínas |
| ENZYMES | 600 | 6 (100 por clase) | 3 | Enzimas |
| IMDB-BINARY | 1000 | 2 (500 / 500) | 0 | Redes sociales |
| REDDIT-BINARY | 2000 | 2 (1000 / 1000) | 0 | Redes sociales |

### Enfoque

**Modelos comparados** (PyTorch Geometric):

| Modelo | PE espectral | Cómo la incorpora |
|---|---|---|
| GCN | No | 3 × `GCNConv` + `global_mean_pool` (modelo base) |
| GCNEig | Sí | Concatena `[x | PE]` a la entrada |
| GCNEigDecoupled | Sí | `x` pasa por GCN y PE por una capa lineal; se combinan antes de la última convolución |
| GIN / GIN + PE | No / Sí | 2 × `GINConv` + BatchNorm + `global_add_pool` |
| Net (MinCut Pooling) | Según el dataset | *Pooling* jerárquico con `dense_mincut_pool` (evaluación adicional) |

El PE se precalcula una sola vez por grafo (`add_laplacian_pe`) y se guarda en `data.pe`. Si un grafo tiene menos nodos que `k`, se rellena con ceros. En IMDB-BINARY y REDDIT-BINARY no hay atributos de nodo, así que el PE es la única entrada y no hay GCN base.

**Protocolo.** Cada notebook organiza la experimentación en estudios con una pregunta concreta:

1. ¿Ayuda la información espectral? (GCN frente a GCNEig y GCNEigDecoupled, `k=4`, `hidden=64`)
2. ¿Cuántos autovectores? (`k ∈ {2, 4, 8}`)
3. ¿La mejora se debe a la información espectral o a la capacidad del modelo? (`hidden ∈ {32, 64, 128}`)
4. ¿Se mantiene con otra capa convolucional? (GIN con y sin PE)

Cada configuración se evalúa con **10 semillas**, una partición *train/test* 75/25 distinta por semilla, 100 épocas, Adam (`lr=0.01`, `weight_decay=5e-4`) y `batch_size=64`. Se reportan la *accuracy* media ± desviación típica y la mejor *accuracy*.

### Resultados

*Accuracy* en test (%), media ± desviación típica sobre 10 semillas. Valores tomados de las salidas de cada notebook.

| Dataset | Modelo base sin PE | Mejor modelo con PE espectral | Net / MinCut Pooling |
|---|---:|---:|---:|
| MUTAG | GCN: 74.04 ± 4.93 | GCNEig (k=2, h=64): **80.64 ± 7.15** | 84.74 ± 1.58 |
| PROTEINS | GCN: 69.75 ± 3.78 | GCNEigDecoupled (k=2, h=64): **74.12 ± 2.31** | 76.77 ± 1.62 |
| ENZYMES | GCN: 25.00 ± 4.75 | GCNEig (k=4, h=128): **26.87 ± 3.63** | 32.93 ± 5.72 |
| IMDB-BINARY | — (sin atributos) | GIN + PE (k=2, h=128): **69.64 ± 2.21** | 60.84 ± 2.79 |
| REDDIT-BINARY | — (sin atributos) | GCNEig (k=8, h=64): **82.66 ± 1.37** | 79.00 (1 sola semilla) |

Conclusiones principales (detalladas en cada notebook):

- En MUTAG y PROTEINS, la PE espectral mejora claramente a la GCN base: +6.6 y +4.4 puntos.
- En ENZYMES (6 clases), la mejora es marginal y depende de la configuración.
- Aumentar `k` o `hidden` no mejora de forma monótona, lo que indica que la mejora no se explica solo por la capacidad del modelo.
- En los grafos sin atributos (IMDB-BINARY, REDDIT-BINARY), la PE espectral basta para superar con holgura el 50 % de azar.
- Los notebooks comparan además estos resultados con los de una tesis de referencia facilitada en la asignatura (GCN/GIN/GatedGCN con distintos PE). Referencia bibliográfica completa: **PENDIENTE**.

Cada notebook incluye además un EDA del dataset, proyecciones t-SNE de los *embeddings* de grafo y una evaluación del mejor modelo.

### Estructura

```
notebooks/
  01_MUTAG.ipynb
  02_PROTEINS.ipynb
  03_ENZYMES.ipynb
  04_IMDB-BINARY.ipynb
  05_REDDIT-BINARY.ipynb
requirements.txt
```

Los notebooks son independientes entre sí y comparten la misma estructura.

### Cómo reproducirlo

Requisitos: Python 3.12. Basta con CPU, aunque REDDIT-BINARY (grafos grandes) es bastante más lento.

```bash
git clone https://github.com/lvs42/spectral-gnn-graph-classification.git
cd spectral-gnn-graph-classification
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
jupyter notebook notebooks/01_MUTAG.ipynb
```

- La primera celda de código de cada notebook ejecuta `!pip install git+https://github.com/pyg-team/pytorch_geometric.git`, que instala la versión en desarrollo de PyG. Si ya has instalado `requirements.txt`, sáltate esa línea para mantener las versiones fijadas.
- El dataset se descarga en `data/TUDataset/`, relativo a la carpeta desde la que se lanza Jupyter.
- En Linux, para evitar la versión de PyTorch con CUDA, puedes instalar antes `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`.

### Limitaciones

- Solo hay partición *train/test*, sin validación. Los hiperparámetros se comparan directamente sobre test, lo que puede sobrestimar el rendimiento.
- En la evaluación con Net / MinCut Pooling, el conjunto de validación usado para el *early stopping* es el mismo que el de test. Esas cifras son optimistas.
- En REDDIT-BINARY, Net se evaluó con una sola semilla por coste computacional.
- Desviaciones típicas altas en MUTAG (dataset de 188 grafos): las diferencias entre configuraciones cercanas no son concluyentes.
- La comparación con el estado del arte es orientativa: los protocolos no son idénticos.
- Los resultados se obtuvieron en un entorno conda con Python 3.10 y PyG instalado desde GitHub. `requirements.txt` fija las versiones con las que se ha verificado el código en Python 3.12.
- Reproducibilidad: al re-ejecutar MUTAG con las versiones fijadas, los modelos sin PE reproducen exactamente las cifras (GCN 74.04 ± 4.93, GIN 75.96 ± 13.66), pero los modelos con PE varían entre 1 y 3 puntos (el mejor obtiene 79.57 ± 4.28 frente a 80.64 ± 7.15). La causa probable es que los autovectores se calculan con `np.linalg.eig`, cuyo signo y orden ante autovalores repetidos no son únicos y dependen de la versión de numpy/LAPACK. La conclusión principal (PE > GCN base) se mantiene.

### Autoría

**Lucila Vázquez Soriano**. Práctica final de la asignatura *Machine Learning* del Máster Universitario en Ciencia de Datos (Universidad de Alicante), 2026.

### Licencia

Código bajo licencia [MIT](LICENSE).

---

## English

### Problem

Graph classification means assigning a label to a whole graph: whether a molecule is mutagenic, which class an enzyme belongs to, which community a Reddit thread comes from… Message-passing GNNs (GCN, GIN) only "see" each node's neighbours, so they struggle to capture where a node sits structurally within the graph.

This project studies **whether adding spectral graph information as a positional encoding (PE) improves classification**. The spectral information is the first `k` eigenvectors of the normalized Laplacian. The study covers five TUDataset benchmarks.

### Data

All five [TUDataset](https://chrsmrrs.github.io/datasets/) datasets are downloaded automatically by PyTorch Geometric into `data/TUDataset/` (that folder is git-ignored).

| Dataset | Graphs | Classes | Node features | Domain |
|---|---:|---:|---:|---|
| MUTAG | 188 | 2 (125 / 63) | 7 | Molecules |
| PROTEINS | 1113 | 2 (663 / 450) | 3 | Proteins |
| ENZYMES | 600 | 6 (100 each) | 3 | Enzymes |
| IMDB-BINARY | 1000 | 2 (500 / 500) | 0 | Social networks |
| REDDIT-BINARY | 2000 | 2 (1000 / 1000) | 0 | Social networks |

### Approach

**Models compared** (PyTorch Geometric):

| Model | Spectral PE | How it is used |
|---|---|---|
| GCN | No | 3 × `GCNConv` + `global_mean_pool` (baseline) |
| GCNEig | Yes | Concatenates `[x | PE]` at the input |
| GCNEigDecoupled | Yes | `x` goes through GCN and PE through a linear layer; they are merged before the last convolution |
| GIN / GIN + PE | No / Yes | 2 × `GINConv` + BatchNorm + `global_add_pool` |
| Net (MinCut Pooling) | Depends on dataset | Hierarchical pooling with `dense_mincut_pool` (additional evaluation) |

The PE is precomputed once per graph (`add_laplacian_pe`) and stored in `data.pe`; graphs with fewer than `k` nodes are zero-padded. IMDB-BINARY and REDDIT-BINARY have no node features, so the PE is the only input and there is no GCN baseline.

**Protocol.** Each notebook is organized into studies that each answer one question:

1. Does spectral information help? (GCN vs GCNEig and GCNEigDecoupled, `k=4`, `hidden=64`)
2. How many eigenvectors? (`k ∈ {2, 4, 8}`)
3. Is the gain due to the spectral information or to model capacity? (`hidden ∈ {32, 64, 128}`)
4. Does it hold with another convolution type? (GIN with and without PE)

Each configuration is evaluated over **10 seeds**, with a different 75/25 train/test split per seed, 100 epochs, Adam (`lr=0.01`, `weight_decay=5e-4`) and `batch_size=64`. Mean ± std and best accuracy are reported.

### Results

Test accuracy (%), mean ± std over 10 seeds. Values are taken from each notebook's outputs.

| Dataset | Baseline without PE | Best model with spectral PE | Net / MinCut Pooling |
|---|---:|---:|---:|
| MUTAG | GCN: 74.04 ± 4.93 | GCNEig (k=2, h=64): **80.64 ± 7.15** | 84.74 ± 1.58 |
| PROTEINS | GCN: 69.75 ± 3.78 | GCNEigDecoupled (k=2, h=64): **74.12 ± 2.31** | 76.77 ± 1.62 |
| ENZYMES | GCN: 25.00 ± 4.75 | GCNEig (k=4, h=128): **26.87 ± 3.63** | 32.93 ± 5.72 |
| IMDB-BINARY | — (no features) | GIN + PE (k=2, h=128): **69.64 ± 2.21** | 60.84 ± 2.79 |
| REDDIT-BINARY | — (no features) | GCNEig (k=8, h=64): **82.66 ± 1.37** | 79.00 (single seed) |

Key findings (discussed in detail in each notebook):

- On MUTAG and PROTEINS, spectral PE clearly improves on the GCN baseline: +6.6 and +4.4 points.
- On ENZYMES (6 classes), the gain is marginal and depends on the configuration.
- Increasing `k` or `hidden` does not help monotonically, which suggests the gain is not just extra model capacity.
- On featureless graphs (IMDB-BINARY, REDDIT-BINARY), spectral PE alone is enough to beat the 50% chance level comfortably.
- The notebooks also compare these results with a reference thesis provided in the course (GCN/GIN/GatedGCN with several PEs). Full citation: **PENDING**.

Each notebook also includes a dataset EDA, t-SNE projections of the graph embeddings and an evaluation of the best model.

### Repository layout

```
notebooks/
  01_MUTAG.ipynb
  02_PROTEINS.ipynb
  03_ENZYMES.ipynb
  04_IMDB-BINARY.ipynb
  05_REDDIT-BINARY.ipynb
requirements.txt
```

The notebooks are independent of each other and share the same structure.

### How to reproduce

Requirements: Python 3.12. A CPU is enough, although REDDIT-BINARY (large graphs) is noticeably slower.

```bash
git clone https://github.com/lvs42/spectral-gnn-graph-classification.git
cd spectral-gnn-graph-classification
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
jupyter notebook notebooks/01_MUTAG.ipynb
```

- The first code cell of each notebook runs `!pip install git+https://github.com/pyg-team/pytorch_geometric.git`, which installs the development version of PyG. If you already installed `requirements.txt`, skip that line to keep the pinned versions.
- The dataset is downloaded into `data/TUDataset/`, relative to the folder Jupyter is launched from.
- On Linux, to avoid the CUDA build of PyTorch, first run `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`.

### Limitations

- There is only a train/test split, with no validation set. Hyperparameters are compared directly on test, which can overestimate performance.
- In the Net / MinCut Pooling evaluation, the validation set used for early stopping is the test set, so those numbers are optimistic.
- On REDDIT-BINARY, Net was evaluated with a single seed because of compute cost.
- Standard deviations are high on MUTAG (188 graphs), so differences between close configurations are not conclusive.
- The state-of-the-art comparison is only indicative, because the protocols are not identical.
- The results were produced in a conda environment with Python 3.10 and PyG installed from GitHub. `requirements.txt` pins the versions the code was verified with on Python 3.12.
- Reproducibility: when MUTAG is re-run with the pinned versions, the models without PE reproduce the numbers exactly (GCN 74.04 ± 4.93, GIN 75.96 ± 13.66), but the PE models shift by 1–3 points (the best reaches 79.57 ± 4.28 vs 80.64 ± 7.15). The likely cause is that eigenvectors are computed with `np.linalg.eig`, whose sign and ordering for repeated eigenvalues are not unique and depend on the numpy/LAPACK version. The main conclusion (PE > GCN baseline) still holds.

### Author

**Lucila Vázquez Soriano**. Final project for the *Machine Learning* course of the MSc in Data Science (University of Alicante), 2026.

### License

Code released under the [MIT License](LICENSE).
