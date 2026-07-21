# AI Airside Safety Analyst

A local multi-model computer-vision prototype for foreign object debris (FOD) detection and contextual risk assessment in airport apron, runway, and taxiway imagery.

> Research and portfolio prototype. Not certified for operational airport safety decisions.

## Components

- **FOD-YOLO11:** airport-specific debris detection
- **YOLOv8:** general known-object detection
- **YOLOE:** open-vocabulary auxiliary detection
- **Gemma4 via Ollama:** auxiliary scene interpretation
- **PatchCore:** prototype anomaly heatmap
- **Python rule engine:** deterministic evidence fusion and risk
- **Streamlit:** interface and incident reports

## Trust policy

Only YOLOv8 and FOD-YOLO11 detector-backed findings may affect final risk. Gemma4-only and YOLOE-only observations remain unverified auxiliary evidence. The current prototype PatchCore checkpoint does not affect risk.

## FOD-YOLO11 test results

| Metric | Result |
|---|---:|
| Precision | 0.996 |
| Recall | 0.993 |
| mAP50 | 0.993 |
| mAP50-95 | 0.911 |

These results are dataset-specific and do not establish production readiness.

## Requirements

- Windows 10/11 or compatible Python environment
- Python 3.11 recommended
- Ollama with `gemma4:e4b`
- Model weights described in `models/README.md`

## Installation

```powershell
git clone <repository-url>
cd <repository-folder>
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Prepare Ollama:

```powershell
ollama pull gemma4:e4b
ollama serve
```

Place the required weights under `models/`, then run in another terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501`.

## Expected model paths

```text
models/fod_yolo11n_fod_a_v1.pt
models/patchcore_airside_prototype.ckpt
```

## Data

The FOD-A dataset is not included. `prepare_fod_a_yolo.py` converts its Pascal VOC structure into the YOLO layout used for training. Users must review the dataset terms and redistribution permissions.

## Known limitations

- PatchCore was trained from augmented copies of one normal image.
- Gemma4 and YOLOE may produce false observations.
- Independent, diverse real-airside validation is still required.
- Camera calibration and temporal video confirmation are not implemented.

## Safety notice

For research, demonstration, and decision-support experimentation only. It must not independently control or authorize airport operations.

## License

This project is distributed under the GNU Affero General Public License v3.0.
See LICENSE and THIRD_PARTY_NOTICES.md.

## External evaluation

A preliminary external-data evaluation and its limitations are documented in [docs/EXTERNAL_EVALUATION.md](docs/EXTERNAL_EVALUATION.md).
