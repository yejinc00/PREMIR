<p align="center">
  <img src="https://github.com/yejinc00/PREMIR/blob/main/assets/PREMIR_logo.png" alt="PREMIR-Logo" style="width: 30%; display: block; margin: auto;">
</p>

<h1 align="center">🔎 PREMIR 🔍</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2508.17079"><img src="https://img.shields.io/badge/arXiv-2508.17079-b31b1b.svg" alt="arXiv"></a>
</p>

<p align="center">
  ⚡ A repository for GPU-free Multimodal Document Retrieval (no local GPU required) 🚀 ⚡ <br>
</p>


## 🔥 Updates
📆[2025-08-25] 🎈 Our paper, code and dataset are released! 🎈

<!-- ## TODO
[V] Quick start (ViDoSeek sample) \
[V] PREMIR (Eval Reconstruction with ViDoSeek & REAL-MM-RAG) \
[] CT2C, Allganize (license check required) \
[] Personal Document Generation \
[] Fully privately operated (using open-source MLLMs & LLMs in PreQ generation) \
[] Web demo page -->


## ⚙️ Installation
```bash
conda create --name premir python=3.12
conda activate premir
pip install -r requirements.txt
export OPENAI_API_KEY="YOUR-API-KEY"
```


## 🚀 Quick Start (with ViDoSeek)

### 1. Dataset Setup

Download and prepare the required datasets:

#### Download Links:
- **[PreQs](https://drive.google.com/file/d/1zhbWZ2NxyeGsuM9rZr1H4Nz5qPim_rTp/view?usp=sharing)** - Pre-generated questions
- **[PreQ Embeddings](https://drive.google.com/file/d/16cveAvb4Sp9sdWoNnJEk2EiaWdoy7MVS/view?usp=sharing)** - Pre-generated question embeddings
- **[Eval Query Corpus](https://drive.google.com/file/d/19FJCGRA3JEab7Q_HJ7u8imoZJSRvdXAF/view?usp=sharing)** - Evaluation query corpus  

#### Setup Commands:
```bash
# (1) Create directory structure
mkdir -p data/vidoseek

# (2) Locate PreQs
mv vidoseek_VQTQMQ_50.jsonl ./data/vidoseek

# (3) Locate PreQ Embeddings
unzip vidoseek.zip -d ./logs/

# (4) Locate Eval Query Corpus
mv test_vidoseek.json ./data/vidoseek
```

### 2. Retrieval
In the Quick Start section, this step utilizes downloaded PreQ embeddings to perform retrieval.
The script performs three main operations:
1. **PreQ Embedding Loading**: Loads the pre-generated PreQ embeddings from `./logs/`
2. **Eval Query Embedding Generation**: Creates embeddings for evaluation query corpus
3. **Retrieval Process**: Performs retrieval using the loaded PreQ embeddings

```bash
cd src
python retrieval.py --dataset_type vidoseek --preq_type VQTQMQ_50
```

### 3. Q-clustering
This script performs question clustering on the retrieved PreQ results to group similar questions together.

- `file_path`: Path to the retrieval result file from step 2 (e.g., `../result/vidoseek/vidoseek_VQTQMQ_50_False_None_retrieval_result.csv`)
- `top_k`: Hyperparameter that determines the number of retrieved PreQ to be clustered

```bash
python qcluster.py --file_path '/path/to/2/output' --top_k 170 --dataset vidoseek
```



## 🔎 PREMIR
### 1. Dataset Setting
All execution codes for the Dataset Setting should be run from the `./data` folder.
```bash
cd ./data
```
1. ViDoSeek
    ```bash
    huggingface-cli download autumncc/ViDoSeek --repo-type dataset --local-dir .
    mkdir -p vidoseek
    unzip -o vidoseek_pdf_document.zip -d vidoseek/
    mv vidoseek.json ./vidoseek
    python ./scripts/pdf2images.py
    ```

2. REAL-MM-RAG-Bench
    ```
    python ./scripts/data_construction.py
    ```

3. Structure
    ```
    └── data 
        ├── vidoseek 
        │   ├── pdf # not used
        │   │   ├── XXX.pdf
        │   │   └── ...
        │   ├── img
        │   │   ├── XXX.jpg
        │   │   └── ...
        │   └── vidoseek.jsonl
        └── realmmrag
            ├── img
            │   ├── XXX.jpg
            │   └── ...
            └── realmmrag.json
    ```


### 2. Offline Phase
All execution codes for the Offline Phase should be run from the `./src` folder.
```bash
cd ./src
```

#### 2-1. Document Parsing & OCR

(1) Document Parsing, faster with GPU
- `lang`: Choose language: 'en', 'korean', 'ch' options
    ```bash
    mineru -p ../data/vidoseek/img \
        -o ../data/vidoseek/parsed \
        --lang en
    ```

(2) OCR and Captioning
- `lang`: Choose language: 'en', 'korean', 'ch' options
    ```bash
    python parse.py --dataset_type vidoseek \
        --lang en
    ```

#### 2-2. PreQ Generation
You can choose between two options: (1) Direct API request method, (2) Batch API request method

(1) Direct Request Method (utilizing multiprocessing/multithreading)

- `modality_type`: Choose question type to generate (ex: TQ, VQ, MQ)
- `max_preq_num`: Number of preliminary questions to be generated per document page
    ```bash
    python preq_gen.py --request_type "direct_request" \
        --dataset_type "vidoseek" \
        --modality_type "MQ" \ 
        --max_preq_num 5
    ```

(2) Batch Request Method (Recommended: Data collection within 24 hours, 2x cheaper)
- When you make a request as shown below, a **BATCH TIME STRING** like `25-08-23-14-21-44-knbh` will be output. Record this and use it for check/pull/cancel operations.
- `modality_type`: Choose question type to generate (ex: TQ, VQ, MQ)
- `max_preq_num`: Number of preliminary questions to be generated per document page
    
    ```bash
    # (1) Batch job request (Recording BATCH TIME STRING is essential)
    python preq_gen.py --request_type "batch_request" \
        --dataset_type "vidoseek" \
        --modality_type "MQ" \ 
        --max_preq_num 5 

    # (2-1) Check batch job status (Expected completion within 24 hours)
    python preq_gen.py --request_type "batch_check" \
        --batch_request_time "25-08-23-14-21-44-knbh"
    
    # (2-2) Cancel batch job (if needed)
    python preq_gen.py --request_type "batch_cancel" \
        --batch_request_time "25-08-23-14-21-44-knbh"

    # (3) Collect batch results
    python preq_gen.py --request_type "batch_pull" \
        --batch_request_time "25-08-23-14-21-44-knbh"
    ```

### 3. Online Phase
All execution codes for the Online Phase should be run from the `./src` folder.
```bash
cd ./src
```

#### 3-1. PreQ Data Setting
This step prepares the PreQ data for retrieval by merging different question types and setting up the evaluation query corpus.

1. **Merge PreQ Files**: Combines VQ/TQ/MQ jsonl files to create `{benchname}_VQTQMQ_{preQ_num}.jsonl` under `./data/{benchname}`
    ```bash
    python preq_merge.py --dataset_type "vidoseek" \
        --max_preq_num 5
    ```
2. **Setup Evaluation Corpus**: Locate the evaluation query corpus `test_{benchname}.json` under `./data/{benchname}`


#### 3-2. Retrieval
This script performs three main operations:
1. **PreQ Embedding Generation**: Creates embeddings for PreQ (VQ+TQ+MQ) data
2. **Eval Query Embedding Generation**: Creates embeddings for evaluation query corpus
3. **Retrieval Process**: Performs the actual retrieval using the generated embeddings

    ```bash
    python retrieval.py --dataset_type vidoseek --preq_type VQTQMQ_50
    ```

#### 3-3. Q-clustering
This script performs question clustering on the retrieved PreQ results.

- `file_path`: Path to the retrieval result file from step 3-2 (e.g., `../result/{benchname}/vidoseek_VQTQMQ_50_False_None_retrieval_result.csv`)
- `top_k`: Hyperparameter that determines the number of retrieved PreQ to be clustered per query

    ```bash
    python qcluster.py --file_path '/path/to/2/output' --top_k 170 --dataset vidoseek
    ```

<!-- ## ⭐ Build Your Own Document Retriever!
### Offline Phase
1. Document Parsing & OCR
    ```
    ./samples => input document path
    ```

2. PreQ Generation
    ```
    API key setting
    ```


### Online Phase
1. Only Retrieve Document


2. Retrieve => than Generation -->



## 👏 Acknowledgements
We would like to thank **[MinerU](https://github.com/opendatalab/MinerU)**, an open-source document parsing project that facilitated parts of this work.

<!-- ## ⭐ Star History -->


<!-- ## Citation -->
