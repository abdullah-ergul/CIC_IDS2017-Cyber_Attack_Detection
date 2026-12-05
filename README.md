# GPU-Accelerated Intrusion Detection on CIC-IDS2017

A comparative benchmark of **Spark RAPIDS ML, RAPIDS cuML, Ray, XGBoost and PyTorch** for binary network intrusion detection. The study evaluates classification performance, training time, resource consumption and scalability on a single NVIDIA A100 GPU using the full CIC-IDS2017 MachineLearningCSV dataset after preprocessing.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.5-E25A1C?logo=apachespark&logoColor=white)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20A100-76B900?logo=nvidia&logoColor=white)

**Author:** Abdullah ERGÜL<br>
**Academic context:** Big Data Analytics course project, M.Sc. in Computer Science, Kocaeli University, 2026.<br>
**Full report (Turkish):** [Report_TR.pdf](reports/Report_TR.pdf)

## Overview

The project investigates whether GPU-accelerated machine learning frameworks offer different accuracy–cost trade-offs under a common evaluation protocol. It also measures the additional execution cost of Spark and Ray in a single-machine, single-GPU environment.

- All **2,830,743** original flow records are included in preprocessing; **2,498,824** records remain after exact feature-vector deduplication.
- Seven model/framework combinations are evaluated using identical training and holdout partitions, with 3-fold stratified cross-validation on the training set.
- Direct GPU execution is compared with Spark RAPIDS ML and Ray-managed execution.
- Four model variants are evaluated at five training-set sizes from 20,000 to 500,000 records, with full-training results provided separately.

## Dataset and preprocessing

[CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) was collected by the Canadian Institute for Cybersecurity at the University of New Brunswick over five days (July 3–7, 2017). This project uses the **MachineLearningCSV** version, obtained from the [unofficial Hugging Face mirror](https://huggingface.co/datasets/bencorn/CICIDS2017). Features describe network flows, rather than raw PCAP packets.

| Dataset property | Value |
| :--- | ---: |
| Original records | 2,830,743 |
| Removed duplicate feature vectors | 331,919 (11.73%) |
| Records after cleaning | 2,498,824 |
| Features (excluding label) | 78 |
| Normal flows | 2,073,090 |
| Attack flows | 425,734 |
| Attack proportion | 17.04% |
| Training records (80%) | 1,999,059 |
| Holdout test records (20%) | 499,765 |

All original attack categories are mapped to the binary target: `BENIGN = 0`, `ATTACK = 1`. Original attack labels are retained for stratification.

| Day | Normal | Attack | Total |
| :--- | ---: | ---: | ---: |
| Monday | 492,927 | 0 | 492,927 |
| Tuesday | 397,529 | 9,152 | 406,681 |
| Wednesday | 393,105 | 193,616 | 586,721 |
| Thursday | 394,436 | 2,179 | 396,615 |
| Friday | 395,093 | 220,787 | 615,880 |
| **Total** | **2,073,090** | **425,734** | **2,498,824** |

### Experimental pipeline

```mermaid
flowchart TD
    A[CIC-IDS2017 MachineLearningCSV] --> B[PySpark: parsing and cleaning]
    B --> C[Day-partitioned Parquet with binary labels]
    C --> D[Exact feature-vector deduplication]
    D --> E[Stratified 80/20 split]
    E --> F[80% training pool]
    E --> G[20% holdout test]
    F --> H[3-fold stratified cross-validation]
    H --> I[Fit each model on full training pool]
    I --> J[Holdout evaluation and resource measurements]
    G --> J
    F --> K[Training-size scalability experiments]
    K --> J
```

Spark reads and casts the CSV features, marks infinite values as missing and writes Parquet partitioned by recording day. Missing/non-finite feature values are replaced with zero when preparing the NumPy feature matrix. Exact feature vectors are deduplicated before splitting. The `StandardScaler` is fitted only on the relevant training partition and then applied to validation or test data. The random seed is **41**.

The split is **stratified at the record level**, not day-, connection- or session-independent. The test set is not used to fit models or preprocessing parameters; it is used for the final and training-size evaluations. Each CV fold uses 1,332,706 training and 666,353 validation records.

## Models and technologies

| Model | Framework | Main settings |
| :--- | :--- | :--- |
| Random Forest | Spark RAPIDS ML | 100 trees, depth 10, maxBins 32, one GPU worker |
| Logistic Regression | Spark RAPIDS ML | maxIter 200, regParam 0.01, one GPU worker |
| Random Forest | cuML | 100 trees, depth 10, n_bins 32 |
| Logistic Regression | cuML | max_iter 200, C = 1.0 |
| XGBoost | XGBoost CUDA | 120 trees, depth 10, learning rate 0.10, subsample 0.9, colsample_bytree 0.9, hist |
| Ray XGBoost | Ray + XGBoost CUDA | Same XGBoost settings; one remote task with one GPU |
| Multilayer Perceptron | PyTorch | 78 → 128 → 64 → 1, ReLU, dropout 0.15, Adam (0.001), 12 epochs, batch size 2048 |

**Framework scope:** Spark performs parallel data preparation in local mode and uses Spark RAPIDS ML (a GPU-accelerated library with a Spark MLlib-compatible API) for RF/LR training. Ray schedules the same XGBoost training as a single GPU remote task. This is **not** a multi-node or multi-GPU distributed-training benchmark. The direct cuML and XGBoost variants serve as GPU baselines.

## Experimental environment

| Component | Reported configuration |
| :--- | :--- |
| Platform | Google Colab |
| GPU | NVIDIA A100-SXM4-80GB |
| CPU allocation | 2 cores |
| System RAM | 179.4 GB |
| Python | 3.13 |
| RAPIDS / Spark RAPIDS ML | 26.06 / 26.06.0 |

Metrics include macro-F1, weighted F1, accuracy, attack recall, false-positive rate (FPR), false negatives, preparation/fit/prediction/end-to-end time, peak system RAM and peak GPU VRAM. Timings use `time.perf_counter`; RAM and VRAM are sampled every 0.15 s via `psutil` and NVML. The recorded end-to-end time refers to the measured model pipeline, not a complete cold-start run including dependency installation and dataset download.

## Results

### 3-fold cross-validation

| Model | Macro-F1 (mean ± SD) | Weighted F1 | Mean fit (s) |
| :--- | ---: | ---: | ---: |
| XGBoost GPU | **0.9990 ± 0.0000** | 0.9994 | 1.24 |
| Ray XGBoost GPU | **0.9990 ± 0.0000** | 0.9994 | 1.80 |
| Spark RAPIDS RF | 0.9937 ± 0.0002 | 0.9964 | 39.28 |
| cuML RF | 0.9935 ± 0.0003 | 0.9964 | 9.67 |
| PyTorch MLP | 0.9870 ± 0.0061 | 0.9926 | 13.20 |
| cuML LR | 0.9206 ± 0.0014 | 0.9553 | 0.45 |
| Spark RAPIDS LR | 0.8343 ± 0.0006 | 0.9140 | 26.67 |

Standard deviations are rounded to four decimal places and describe variation across the three folds, not repeated timing runs.

### Holdout test performance

| Model | Macro-F1 | Weighted F1 | Accuracy | Attack recall | FPR | Missed attacks |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost GPU | **0.9989** | 0.9994 | 0.9994 | 0.9985 | 0.0004 | **130** |
| Ray XGBoost GPU | **0.9989** | 0.9994 | 0.9994 | 0.9985 | 0.0004 | **130** |
| Spark RAPIDS RF | 0.9939 | 0.9966 | 0.9966 | 0.9812 | 0.0002 | 1,605 |
| cuML RF | 0.9939 | 0.9965 | 0.9966 | 0.9810 | 0.0002 | 1,620 |
| PyTorch MLP | 0.9905 | 0.9947 | 0.9947 | 0.9788 | 0.0021 | 1,806 |
| cuML LR | 0.9194 | 0.9546 | 0.9549 | 0.8557 | 0.0248 | 12,287 |
| Spark RAPIDS LR | 0.8330 | 0.9133 | 0.9219 | 0.5642 | 0.0046 | 37,105 |

### Computational cost

| Model | Fit (s) | End-to-end (s) | Peak RAM (GB) | Peak VRAM (GB) |
| :--- | ---: | ---: | ---: | ---: |
| cuML LR | 0.53 | 0.73 | 9.47 | 2.25 |
| XGBoost GPU | 1.42 | 1.60 | 9.49 | 2.62 |
| Ray XGBoost GPU | 2.42 | 4.39 | 10.53 | 3.66 |
| cuML RF | 14.65 | 15.31 | 9.44 | 2.87 |
| PyTorch MLP | 20.04 | 20.23 | 9.51 | 2.35 |
| Spark RAPIDS LR | 37.53 | 56.59 | 11.55 | 52.85 |
| Spark RAPIDS RF | 57.39 | 74.73 | 13.13 | 2.54 |

![Holdout model comparison: macro-F1, training time, peak system RAM and peak GPU VRAM](assets/model-comparison.png)

*Figure 1. Holdout performance and resource usage, reproduced from the Turkish project report (p. 6). The Macro-F1 axis starts at 0.80. Memory measurements are system-/device-wide rather than model-exclusive. The high Spark RAPIDS LR VRAM reading may reflect a reserved memory pool; the cause was not independently verified.*

### Training-size scalability

![Macro-F1 and training time as a function of training-set size for cuML RF, Spark RAPIDS RF, XGBoost and Ray XGBoost](assets/scalability.png)

*Figure 2. Training-size scaling from the project report (p. 8). All subsets are evaluated on the same holdout set. The two XGBoost Macro-F1 curves overlap.*

| Training records | cuML RF F1 / fit (s) | Spark RAPIDS RF F1 / fit (s) | XGBoost GPU F1 / fit (s) | Ray XGBoost GPU F1 / fit (s) |
| ---: | ---: | ---: | ---: | ---: |
| 20,000 | 0.9921 / 0.25 | 0.9924 / 5.94 | 0.9964 / 0.35 | 0.9964 / 0.68 |
| 60,000 | 0.9930 / 0.47 | 0.9929 / 3.23 | 0.9979 / 0.38 | 0.9979 / 0.76 |
| 120,000 | 0.9935 / 0.81 | 0.9935 / 4.48 | 0.9984 / 0.43 | 0.9984 / 0.84 |
| 180,000 | 0.9937 / 1.26 | 0.9937 / 5.87 | 0.9986 / 0.49 | 0.9986 / 0.90 |
| 500,000 | 0.9936 / 3.40 | 0.9938 / 12.94 | 0.9989 / 0.71 | 0.9989 / 1.21 |
| 1,999,059 (full) | 0.9939 / 14.65 | 0.9939 / 57.39 | 0.9989 / 1.42 | 0.9989 / 2.42 |

The full-training row is from the final holdout experiment and is not plotted in Figure 2.

## Key findings

- **XGBoost offers the best observed accuracy–time trade-off:** 0.9989 holdout macro-F1, 1.42 s fit time and 130 missed attacks. cuML LR is faster in isolation but has considerably lower recall and macro-F1.
- **Spark RF incurs additional execution cost:** Spark RAPIDS RF and cuML RF achieve the same reported 0.9939 holdout macro-F1, while Spark RF takes approximately 3.9× as long to fit. This comparison concerns the tested pipelines, not a general speed ranking of distributed systems.
- **Ray does not improve predictive quality in this setup:** the two XGBoost variants have identical reported classification metrics, but Ray increases the measured end-to-end time from 1.60 s to 4.39 s.
- **Diminishing returns from additional training data:** increasing the training size from 500,000 to 1,999,059 records improves macro-F1 by at most 0.0003 at the reported precision, while increasing computational cost. This is an empirical observation under the selected hyperparameters, not a universal data-size threshold.
- **Memory allocation matters:** Spark RAPIDS LR's unusually high peak VRAM (52.85 GB) should not be interpreted as its intrinsic memory requirement without further profiling.

## Limitations

- Record-level random stratification may place closely related flows from the same attack session in both training and test sets. Exact duplicate removal does not eliminate all such dependencies. CIC-IDS2017 also has documented flow generation and labeling issues ([Engelen et al., 2021](https://doi.org/10.1109/SPW53761.2021.00009)). High holdout scores therefore do not demonstrate real-world generalization to unseen attacks or networks.
- The experiment is binary classification; reliable attack-type-specific performance is not reported for rare categories.
- Experiments use one random seed and one execution per benchmark configuration. CV fold variation is not a measure of timing uncertainty; warm-up and orchestration effects may affect results.
- Logistic regression implementations have different regularization and solver details. cuML LR reached its iteration limit, so results may reflect incomplete convergence. Hyperparameters were not independently optimized for each model.
- RAM/VRAM are system-/device-wide measurements and may include cached or reserved memory; the sampling interval may miss transient peaks.
- Spark and Ray are used on one machine and one GPU. No claims are made about multi-node scaling or distributed speedup.
- The dataset was obtained from an unofficial mirror. Refer to the original dataset provider for provenance and usage terms.

## Running the notebook

The project is designed for **Google Colab with an NVIDIA GPU and sufficient host RAM**. The reported benchmark used an A100 80 GB; other hardware may produce different timings or memory limitations. A compatible CUDA/RAPIDS environment is required.

1. Open the notebook located in notebooks/CIC_IDS2017-Cyber_Attack_Detection.ipynb using Google Colab.
2. Select a GPU runtime and mount Google Drive. Change the `BASE` setting to a directory in your own Drive.
3. Run the notebook's setup cell to install the dependencies (RAPIDS/cuML, PySpark, Spark RAPIDS ML, Ray, XGBoost, PyTorch and supporting packages). The original setup uses Java 17 and Spark 3.5-compatible dependencies.
4. Place the MachineLearningCSV files under `BASE / 'raw'`, or allow the notebook's Hugging Face download step to retrieve them. Keep the temporary Parquet directory on the Colab local disk (`/content/cic_gpu_work/parquet_by_day_gpu`) to avoid relying on intermediate writes to mounted Drive.
5. Run preprocessing, cross-validation, holdout evaluation and scalability cells in order. The notebook displays the result tables and figures directly; no pre-existing result CSV files are required.

Do not assume the same seed alone guarantees identical record membership after rebuilding Spark Parquet files: ordering may differ. Preserve split indices together with a stable record mapping if exact replay is required. Some benchmark results are documented in the accompanying project report.

## Repository layout

```text
CIC_IDS2017-Cyber_Attack_Detection/
├── README.md
├── .gitignore
├── assets/
│   ├── model-comparison.png
│   └── scalability.png
├── reports/
│   └── Report_TR.pdf
├── notebooks/
│   └── CIC_IDS2017-Cyber_Attack_Detection.ipynb
└── LICENSE
```

Raw datasets, generated Parquet files and model weights are not included in this repository.

## References

1. I. Sharafaldin, A. Habibi Lashkari, and A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” ICISSP, 2018. [DOI](https://doi.org/10.5220/0006639801080116)
2. G. Engelen, V. Rimmer, and W. Joosen, “Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study,” IEEE SPW, 2021. [DOI](https://doi.org/10.1109/SPW53761.2021.00009)
3. M. Zaharia et al., “Apache Spark: A Unified Engine for Big Data Processing,” *Communications of the ACM*, 2016. [DOI](https://doi.org/10.1145/2934664)
4. X. Meng et al., “MLlib: Machine Learning in Apache Spark,” *JMLR*, 2016. [Paper](https://jmlr.org/papers/v17/15-237.html)
5. L. Breiman, “Random Forests,” *Machine Learning*, 2001. [DOI](https://doi.org/10.1023/A:1010933404324)
6. T. Chen and C. Guestrin, “XGBoost: A Scalable Tree Boosting System,” KDD, 2016. [DOI](https://doi.org/10.1145/2939672.2939785)
7. P. Moritz et al., “Ray: A Distributed Framework for Emerging AI Applications,” OSDI, 2018. [Paper](https://www.usenix.org/conference/osdi18/presentation/moritz)
8. A. Paszke et al., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” NeurIPS, 2019. [Paper](https://arxiv.org/abs/1912.01703)
9. RAPIDS cuML. [Official repository](https://github.com/rapidsai/cuml)
10. NVIDIA Spark RAPIDS ML. [Official repository](https://github.com/NVIDIA/spark-rapids-ml)
11. F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *JMLR*, 2011. [Paper](https://jmlr.org/papers/v12/pedregosa11a.html)

For the complete bibliography, see [the full report](reports/Report_TR.pdf).

## License and attribution

This is an academic course project. Select a code license with the agreement of author before publishing. The dataset and third-party libraries remain subject to their own terms; a repository code license does not grant rights to redistribute the dataset. The report and figures retain their authorship.
