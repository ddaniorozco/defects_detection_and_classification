# Defect Detection & Classification: Object Detection Training Pipeline

End-to-end pipeline to train, evaluate and run an object detection model that detects and classifies defects in fruits and vegetables from smartphone images. It was built for a production quality-control app for fresh produce.

| | |
|---|---|
| **Model** | Faster R-CNN (TensorFlow Object Detection API) |
| **Classes** | 13-class label map |
| **Result** | F1 score of 0.89 |
| **Infrastructure** | Docker (NVIDIA GPU), AWS EC2 + S3, Azure support, Jenkins |

> Code shared for portfolio purposes. Training data, annotations and trained weights are proprietary and not included. Credentials are read from environment variables and are never stored in the repository.

## Pipeline

```
LabelMe annotations (S3)
        │
        ▼
1. Preprocess ──► COCO format + train / val / test split
        │
        ▼
2. TFRecords ──► COCO → TFRecord
        │
        ▼
3. Training ──► Faster R-CNN on GPU (Docker / EC2), checkpoints synced to S3
        │
        ▼
4. Export ──► frozen inference graph
        │
        ▼
5. Inference & report ──► JSON detections, annotated images, metrics
```

1. **Preprocess** (`automation/training_preprocessor.sh`, `tools/pre_process/`): downloads the raw LabelMe annotations from S3, converts them to COCO format, splits them into train, validation and test sets by configurable percentages, and uploads the splits back to S3.
2. **TFRecords** (`automation/create_tf_records.sh`): converts the COCO splits into TFRecord files with a patched version of the Object Detection API's COCO converter.
3. **Training** (`automation/train.sh`, `train_docker.sh`, `train_ec2.sh`):
   - Runs the Object Detection API training inside a GPU Docker image and resumes from previous checkpoints stored in S3.
   - Syncs new checkpoints back to S3 every 3 minutes (`s3_sync.sh`) and serves TensorBoard.
   - Training jobs are triggered from Jenkins.
4. **Export** (`automation/export_graph_ec2.sh`): exports the trained checkpoint as a frozen inference graph.
5. **Inference & report** (`automation/od_results_exporter.sh`, `tools/report/`): runs batch inference with a configurable confidence threshold and writes JSON detections and annotated images to S3. `metrics_report_w_fruits.py` computes the evaluation metrics.

### Remote orchestration

`automation/src/` contains Python runners that start cloud instances (AWS EC2 by default, Azure through `cloud_provider.py`) and launch each pipeline step on them remotely over SSH (`asyncssh`).

## Tech stack

Python · Bash · TensorFlow Object Detection API · Faster R-CNN · LabelMe · COCO · Docker (NVIDIA GPU) · AWS (EC2, S3, boto3) · Azure (Container Registry, SDK) · Jenkins · TensorBoard

## Repository structure

```
automation/
├── src/                          # Remote runners and cloud instance management (AWS / Azure)
├── training_preprocessor.sh      # 1. LabelMe → COCO + train/val/test split
├── create_tf_records.sh          # 2. COCO → TFRecords
├── train.sh                      # 3. Training (inside the container)
├── train_docker.sh               #    Training launcher with Docker + GPU
├── train_ec2.sh                  #    Training launcher on EC2
├── s3_sync.sh                    #    Periodic checkpoint sync to S3
├── export_graph_ec2.sh           # 4. Frozen graph export
├── od_results_exporter.sh        # 5. Batch inference and results export
└── requirements.txt
tools/
├── pre_process/                  # Preprocessing scripts and label data
└── report/                       # Detector wrapper, results exporter and metrics report
```

## Usage

Each step is a shell script configured through environment variables: S3 paths, split percentages, confidence threshold and cloud credentials. For example, to preprocess a dataset:

```bash
export SOURCE_DIR="s3://<bucket>/<raw-annotations>/"
export TRAIN_DIR="s3://<bucket>/<train>/"
export VAL_DIR="s3://<bucket>/<val>/"
export TEST_DIR="s3://<bucket>/<test>/"
export TEST_PERCENTAGE=<percent>
export VAL_PERCENTAGE=<percent>

bash automation/training_preprocessor.sh
```

The other steps follow the same pattern. Each script prints the variables it expects when it starts.
