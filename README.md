# Benchmarking Protein-Ligand Binding Site Prediction with Pseq2Sites

## Overview

This project evaluates Pseq2Sites, a deep learning model for predicting ligand-binding residues directly from protein sequences. It was conducted as part of my bachelor's thesis at the University of Tehran.

The model combines protein language-model embeddings (ProtT5), a one-dimensional convolutional neural network (1D-CNN), and an attention mechanism to capture local sequence patterns and interactions between residues.

The project focuses on recovering the original pretrained model, benchmarking its predictive performance across four datasets, and investigating how sequence and structural similarity between the recovered training and test sets relates to generalization. The published model weights were used without retraining or modifying the recovered architecture.

---

## Importance of the Project

- Sequence-based prediction can identify potential ligand-binding residues without requiring a three-dimensional protein structure as model input.
- Reliable binding-site prediction is relevant to protein functional annotation and computational drug discovery.
- Benchmarking existing models helps identify their strengths and limitations, particularly when binding residues are much less frequent than non-binding residues.
- Assessing train-test similarity is important for understanding whether performance extends to previously unseen proteins.

---

## Objectives

- Recover a checkpoint-compatible version of Pseq2Sites and its historical datasets.
- Extract protein sequence embeddings using ProtT5.
- Evaluate the pretrained model on COACH420, HOLO4K, and both CSAR NRC-HiQ test sets.
- Compare residue-level and protein-level performance using multiple evaluation metrics.
- Investigate train-test sequence overlap, structural similarity, and model generalization.

---

## Repository Structure

The repository contains the reorganized analysis workflow, saved predictions, figures, and provenance logs.

```text
├── notebooks/                     # 13 sequential Colab notebooks
├── figures/                       # Benchmark and generalization plots
├── results/                       # Predictions and evaluation tables
├── logs/                          # Data and model provenance
└── README.md
```

The notebook workflow is organized into the following stages:

| Notebooks | Stage |
|---|---|
| 01-04 | Environment setup, repository inspection, checkpoint compatibility, and model recovery |
| 05 | ProtT5 embeddings and sample validation |
| 06-07 | COACH420 reconstruction and evaluation |
| 08-09 | Historical dataset recovery and benchmark evaluation |
| 10-11 | Sequence overlap, MMseqs2 similarity, and performance stratification |
| 12 | Targeted TM-align structural similarity pilot |
| 13 | Final validation and release |

---

## Workflow

1. **Model and Dataset Recovery:** Recover the historical model architecture compatible with the released checkpoint and retrieve five historical dataset files from the original repository's Git history.
2. **Data Preprocessing:** Validate protein sequences and binding-site annotations, remove duplicate residue labels, and separately reconstruct a COACH420 cohort from PDB structures and ligand annotations.
3. **Feature Representation:** Generate 1,024-dimensional ProtT5 embeddings for individual protein residues while preserving chain boundaries.
4. **Binding Site Prediction:** Run the pretrained Pseq2Sites model and classify a residue as binding when its sigmoid score exceeds 0.8.
5. **Benchmark Evaluation:** Calculate micro- and macro-averaged precision, recall, specificity, accuracy, F1, F2, MCC, G-mean, AUROC, and average precision (AP).
6. **Sequence Generalization:** Identify exact sequence matches, search for homologous chains using MMseqs2, and assess associations between sequence similarity and predictive performance.
7. **Structural Similarity:** Perform a targeted TM-align pilot to examine whether low sequence identity can coexist with high structural similarity.
8. **Validation:** Independently recalculate metrics from saved predictions and verify output consistency.

---

## Benchmark Datasets

| Dataset | Test records | Amino acid residues | Binding residues |
|---|---:|---:|---:|
| COACH420 | 110 | 32,412 | 1,707 |
| HOLO4K | 1,131 | 564,817 | 28,892 |
| CSAR NRC-HiQ Set 1 | 134 | 54,796 | 2,516 |
| CSAR NRC-HiQ Set 2 | 127 | 45,422 | 2,349 |
| **Total** | **1,502** | **697,447** | **35,464** |

Binding residue counts represent unique positive positions after deduplication. The historical benchmark sets correspond to the original study's unseen-complex datasets, not its structurally screened unseen-protein subsets.

---

## Key Results

### Benchmark Performance (Micro-averaged)

| Dataset | Precision | Recall | F1 | MCC | G-mean | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| COACH420 | 0.175 | 0.951 | 0.296 | 0.347 | 0.845 | 0.929 | 0.398 |
| HOLO4K | 0.196 | 0.858 | 0.320 | 0.354 | 0.834 | 0.904 | 0.340 |
| CSAR Set 1 | 0.183 | 0.977 | 0.308 | 0.373 | 0.878 | 0.959 | 0.532 |
| CSAR Set 2 | 0.191 | 0.968 | 0.320 | 0.375 | 0.867 | 0.951 | 0.501 |

- The checkpoint-compatible model contains 3,592,833 parameters, all loaded successfully without modification.
- An additional 274-record COACH420 cohort was reconstructed and evaluated separately, achieving an AUROC of 0.930 and recall of 0.959.
- Of 1,502 historical test records, 423 (28.2%) contained at least one exact chain sequence found in the recovered training dataset.
- MMseqs2 identified 1,073 test records (71.4%) with a maximum observed qualifying chain identity of at least 90%, using at least 80% query and target coverage.
- The structural pilot identified a test–training pair with only 25.3% sequence identity but a TM-score of 0.853.

The results indicate high sensitivity and ranking performance but relatively low precision. Sequence and structural overlap also highlight the importance of careful dataset selection when evaluating generalization.

---

## Selected Visualizations

### Benchmark Performance

<img width="4170" height="2954" alt="final_benchmark_boxplots" src="https://github.com/user-attachments/assets/998c85c7-1444-4ba6-a921-598437790198" />

### Performance Across Sequence Similarity Groups

<img width="5370" height="3565" alt="sequence_generalization_metrics" src="https://github.com/user-attachments/assets/4597c802-f4c3-4543-b07f-4d638c9b114e" />

### Structural Similarity Analysis

<img width="3270" height="1765" alt="structural_similarity_pilot" src="https://github.com/user-attachments/assets/a0750bd8-a313-4edb-a780-9263c9974e41" />

The three figures are included in the benchmark results archive and will be displayed here when the figures folder is uploaded.

---

## Tools & Dependencies

- Python and Google Colab
- PyTorch: Model inference and neural network implementation
- Hugging Face Transformers & SentencePiece: ProtT5 sequence embeddings
- Biopython: Protein sequence and structure processing
- RDKit & Open Babel: Ligand preprocessing
- NumPy & pandas: Data manipulation
- SciPy & scikit-learn: Statistical analysis and performance evaluation
- MMseqs2: Chain-level sequence similarity analysis
- TM-align: Structural similarity analysis
- Matplotlib: Data visualization

---

## Getting Started

1. Clone the repository:

   ```bash
   git clone https://github.com/AsalRb/Benchmarking_Protein-Ligand_Binding_Site_Prediction_with_Pseq2Sites.git
   ```

2. Review the environment setup and model recovery notebooks after they are added to the repository.
3. Recover the model using [upstream commit 0605b8f](https://github.com/Blue1993/Pseq2Sites/tree/0605b8f5bb304bb66ee8c8f34c68af1a53443e0b) and the historical data provenance recorded in the benchmark logs.
4. Use the saved predictions and evaluation tables to inspect or recalculate the reported results once the results folder is added.

The original Colab workflow uses a pinned ProtT5 revision (`973be27c52ee6474de9c945952a8008aeb2a1a73`). Checkpoint weights, raw datasets, and embeddings are not bundled in the results archive. The complete downstream analysis notebook must still be added before an end-to-end rerun can be offered.

---

## Limitations

- The recovered training file contains 21,669 records, whereas the original paper reports 28,728 complexes. The source of this discrepancy has not been resolved.
- Duplicate binding-residue annotations in COACH420 and HOLO4K were deduplicated.
- Train–test sequence overlap limits conclusions about genuinely novel proteins. The reconstructed COACH420 cohort is not an independent training-excluded test set.
- Structural analysis covers three selected test records and 11 chain comparisons, not an exhaustive structural screen. The original unseen-protein subsets and all published performance values have not been exactly reproduced.

---

## References

- Seo et al. (2024). *Pseq2Sites: Enhancing protein sequence-based ligand binding-site prediction accuracy via the deep convolutional network and attention mechanism.* Engineering Applications of Artificial Intelligence, 127, 107257. [DOI](https://doi.org/10.1016/j.engappai.2023.107257)
- [Original Pseq2Sites repository](https://github.com/Blue1993/Pseq2Sites)
- [ProtTrans / ProtT5](https://huggingface.co/Rostlab/prot_t5_xl_uniref50)
- [P2Rank benchmark datasets](https://github.com/rdk/p2rank-datasets)
- [MMseqs2](https://github.com/soedinglab/MMseqs2)
- [TM-align - Protein Structural Alignment](https://zhanggroup.org/TM-align/)
