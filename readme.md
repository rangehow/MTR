# MTR-Suite


 [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) 

<!-- Brief project description - what does it do? -->
This repository contains the codebase for [MTR-Suite: A Data Synthesis Pipeline, Benchmark, and Models for Conversational Retrieval].

## Table of Contents

*   [License](#license)
*   [Project Structure](#project-structure)
    *   [Directory Overview](#directory-overview)
*   [Main Production Pipeline](#main-production-pipeline)
*   [Limitations](#limitations)
*   [API Access](#api-access)
*   [Hardware Requirements](#hardware-requirements)
*   [Training](#training)
*   [Resources](#resources)
    *   [Datasets](#datasets)
    *   [Models](#models)
*   [Contributing](#contributing)

## License

All resources in this project are open-sourced under the **MIT License**. Please see the `LICENSE` file for more details.

## Project Structure

We strive for a balance between code readability and extensibility. To achieve this, individual functional components are organized into separate directories. Each module is designed to be self-contained and can be run independently of the main project.

**Crucially, each directory contains its own detailed `readme.md` file** to help developers better understand, use, or modify that specific functional module.

Furthermore, every executable script (i.e., those implementing `if __name__ == '__main__':`) has a corresponding example `.sh` file to demonstrate its usage.

### Directory Overview

*   `analysis_of_previous_benchmark/`
    *   Provides fine-grained scoring for the 5 datasets involved in ChatRAG.
*   `data_processing/`
    *   Handles raw data cleaning, mixing, filtering, and chunking.
*   `embedding/`
    *   Implements efficient clustering, including document embedding, FAISS indexing on GPU, and greedy clustering.
*   `eval/`
    *   Manages the evaluation of our experiments, including the embedding-indexing-evaluation sub-pipeline.
*   `generate/`
    *   Responsible for data generation.
*   `model_choice/`
    *   Manages model selection. This module is functionally similar to `analysis_of_previous_benchmark/` and could potentially be merged. However, they are currently separate for convenience due to differences in dataset structures.
*   `train/`
    *   Facilitates training on triplet data (anchor, positive, negatives). Note: Currently supports a single positive example and multiple optional negative examples.
*   `sundries/`
    *   Contains miscellaneous utility scripts, such as uploading datasets to Hugging Face and processing various past benchmark datasets.

## Main Production Pipeline

The main production pipeline, corresponding to the repository structure, is as follows:

`data_processing/` -> `embedding/` -> `generate/`

The primary entry point for each sub-stage is `main.py`. Corresponding example startup scripts can be found in `main.sh`, and parameters are defined in `arg_parser.py` within each respective module's directory.

## Limitations

*   **SGLang for Inference:** We do **not** recommend using SGLang (version 0.4.5) as the inference backend if you aim to completely reproduce our pipeline. This is because some models we utilized (e.g., GLM4) are not yet supported by this version of SGLang. However, for synthesizing your own benchmarks, feel free to use any tool you are familiar with that works well with your chosen models.

## API Access

Due to internal server limitations, this project does not currently access external APIs. If developers are interested in this functionality, please submit an issue to the repository (Pull Requests are also welcome! :)). We will consider adding support for batch requests to OpenAI-type APIs as a TODO item (potentially as a third type of inference backend).

## Hardware Requirements

Please note: To complete all experiments in this project, you will need at least:
*   **6 GPUs with 80GB of VRAM each**
*   Approximately **600GB of system RAM**
    *(Considering that server RAM is typically configured to be at least twice the total VRAM, your primary concern should be ensuring sufficient total VRAM.)*

## Training

The current training scripts in this repository are relatively basic. They only support a **shared encoder** (where query and document embedding models share parameters) and do not support:
*   **Dual encoders** (e.g., similar to DRAGON+)
*   **LLM-based encoders** (e.g., GTE-Qwen)

For more robust and customizable training processes, we recommend referring to the following repositories:
*   **Dual Encoder Training:** See [facebookresearch/DPR](https://github.com/facebookresearch/DPR).
*   **LLM-based Encoder Training:** Refer to the GTE-Qwen training methodology ([Alibaba-NLP/gte-Qwen2-7B-instruct#fine-tuning](https://huggingface.co/Alibaba-NLP/gte-Qwen2-7B-instruct#fine-tuning)), which relies on the external library `modelscope/ms-swift`.
*   Training using [UKPLab/sentence-transformers](https://github.com/UKPLab/sentence-transformers) is also a viable option.

## Resources

During the peer review period, to avoid potentially compromising the double-blind review process, we are temporarily withholding links to external resources. These links will be added to the repository after the review process is complete.

### Datasets

*   **`MTR-DOCUMENT`**: Document collection for retrieval.
*   **`MTR-BENCH`**: Dataset collection for testing.
*   **`MTR-TRAIN`**: Dataset for training.

*(Further details and links will be provided post-review.)*

### Models

*   **`MTR-MODERNBERT-BASE`**
*   **`ChatQA-MODERNBERT-BASE`**

*(Further details, model cards, or links will be provided post-review.)*

## Contributing

We welcome contributions! If you have any questions about using or extending the code, or if you'd like to contribute, please feel free to:
*   Submit an Issue for bugs, questions, or feature requests.
*   Open a Pull Request with your proposed changes.

We appreciate your interest and collaboration!