# 🏗️ System Workflow & Frontend-to-Backend Architecture

## 1. High-Level Architectural Overview

The **PulmoScan-CASP** pulmonary nodule detection system follows a modular, decoupled clinical design. It bridges a high-throughput deep learning inference backend with an interactive clinical PACS (Picture Archiving and Communication System) Streamlit workstation.

The system provides two operational integration modes:
1. **Direct Native Bridge Mode (`app.py`)**: High-performance, in-memory pipeline where Streamlit directly interfaces with the PyTorch runtime on the GPU using `@st.cache_resource`.
2. **Decoupled Client-Server API Mode (`docker-compose.yml` & `app_api.py`)**: Microservice architecture where Streamlit or external hospital PACS viewers communicate with a FastAPI REST API service over asynchronous HTTP.

---

## 2. System Workflow Architecture

```mermaid
flowchart TD
    subgraph Frontend["Streamlit PACS CADx Workstation (app.py)"]
        A["User / Radiologist"] -->|"Uploads CXR / CT / MRI"| B["Streamlit File Uploader & Controls"]
        B --> C["PACS Windowing Filters (Standard, CLAHE, Inverted)"]
        B --> D["Sidebar Configuration (Confidence, NMS, Pixel Spacing)"]
    end

    subgraph BackendEngine["Inference Backend Engine (Direct or FastAPI via app_api.py)"]
        C & D --> E["load_cached_model() (@st.cache_resource)"]
        E --> F["run_clinical_inference()"]
        F --> G["letterbox() Aspect-Ratio Resizing"]
        G --> H["PyTorch CUDA Tensor Transfer (float32 / 255.0)"]
        H --> I["YOLOv5-CASP Forward Pass (CBAM + ASPP + CoT3)"]
        I --> J["non_max_suppression() (IoU=0.45, Conf=0.50)"]
        J --> K["scale_boxes() coordinate restore to (H0, W0)"]
    end

    subgraph ClinicalAnalytics["Clinical Analytics & Reporting Module"]
        K --> L["Anatomical Zonal Mapping (Apical, Perihilar, Basilar)"]
        K --> M["Metric Caliper Estimation (D_mm = D_px * Spacing)"]
        M --> N["Lung-RADS Tier Stratification (2, 3, 4A, 4B)"]
        K --> O["Gaussian Attention Heatmap Synthesis"]
    end

    subgraph Presentation["Streamlit Dual-Viewport UI"]
        L & M & N & O --> P["Dual PACS Viewport (Original vs CAD Overlay)"]
        P --> Q["Telemetry Cards (Count, Max Diameter, Latency ms)"]
        P --> R["ReportLab PDF Exporter (Downloadable CADx Dossier)"]
    end
```

---

## 3. End-to-End Execution Sequence

```mermaid
sequenceDiagram
    autonumber
    actor Radiologist
    participant UI as Streamlit Frontend (app.py)
    participant Cache as @st.cache_resource
    participant Pre as Preprocessing & Filters
    participant Model as YOLOv5-CASP Engine (CUDA)
    participant NMS as Anchor Decoding & NMS
    participant Report as ReportLab PDF Engine

    Radiologist->>UI: Selects model (e.g., X-Nodule SOTA) & Uploads Image
    UI->>Cache: Request model instance for weights
    alt Checkpoint Cached
        Cache-->>UI: Return compiled PyTorch model in eval() mode
    else Cold Start
        Cache->>Model: attempt_load(best.pt, device='cuda:0')
        Model-->>Cache: Model layers fused & compiled
        Cache-->>UI: Return cached PyTorch model
    end

    UI->>Pre: apply_pacs_windowing(image, preset='CLAHE')
    Pre-->>UI: Enhanced RGB buffer

    UI->>Model: run_clinical_inference(processed_pil, model, imgsz=640)
    Note over Model: letterbox() -> Tensor normalization -> Forward pass through CBAM/ASPP/CoT3
    Model->>NMS: Raw bounding-box logits & class confidences
    NMS->>NMS: Suppress redundant boxes (IoU < 0.45, Conf > 0.50)
    NMS-->>UI: Filtered detections, scaled coordinates, and latency (ms)

    UI->>UI: Calculate lesion diameter (mm) & Lung-RADS score
    UI->>UI: Render Gaussian attention heatmap & caliper crosshairs
    UI-->>Radiologist: Display Dual Viewport & Quantitative Telemetry

    opt PDF Generation
        Radiologist->>UI: Clicks "Generate Radiology CAD Report"
        UI->>Report: generate_radiology_pdf(patient_data, detections, lung_rads)
        Report-->>UI: Compiled official PDF buffer
        UI-->>Radiologist: Downloadable CAD Dossier (.pdf)
    end
```

---

## 4. Frontend-to-Backend Integration Details

### Mode 1: Direct Native Bridge (`app.py`)
In standard local deployment, Streamlit executes the Python runtime directly on the GPU host:
- **Zero-Latency In-Memory Sharing**: Images are processed in RAM as NumPy/PIL objects and converted directly to CUDA tensors (`torch.from_numpy(img).to(DEVICE)`), avoiding network transport serialization overhead.
- **Persistent GPU Model Caching**: Streamlit's `@st.cache_resource` decorator caches the PyTorch model checkpoint in VRAM across user reruns:
  ```python
  @st.cache_resource(show_spinner=False)
  def load_cached_model(weights_path: str):
      model = attempt_load(weights_path, device=DEVICE)
      model.eval()
      return model
  ```
- **Interactive Forward Pass**: Forward inference executes in **14.08–25.8 ms** (40–70 FPS), immediately triggering UI re-rendering when users adjust confidence or NMS sliders.

### Mode 2: Microservice REST API Bridge (`app_api.py` & `docker-compose.yml`)
For multi-user hospital networks or PACS container deployments:
- **Backend Service (FastAPI on Port 8000)**:
  - `POST /v1/predict`: Ingests multipart image files, returns JSON responses with bounding box coordinates, confidence scores, normalized centers, estimated diameters (px), and inference latency (ms).
  - `POST /v1/predict/visual`: Ingests image files, returns an annotated visual PNG image stream.
  - `GET /health` & `GET /v1/models`: Monitors server telemetry and model checkpoint statuses.
- **Frontend Service (Streamlit on Port 8501)**:
  - Runs as a PACS client UI (configured in `docker-compose.yml` alongside `api`, which exposes `http://api:8000/v1/predict` for REST clients).

---

## 5. Algorithmic Pipeline Summary

1. **Contrast-Limited Adaptive Histogram Equalization (CLAHE)**: Equalizes localized luminance tiles to amplify subtle micro-nodule edges.
2. **Aspect-Ratio Letterboxing**: Scales images to $640 \times 640$ (or $256 \times 256$) with stride-32 padding.
3. **CBAM Attention Gating**: Computes 1D Channel and 2D Spatial attention to suppress bony thoracic structures (ribs/clavicles).
4. **CoT3 Contextual Transformer**: Captures static 3×3 context and dynamic self-attention to maintain lesion boundary sharpness.
5. **ASPP Multi-Scale Receptive Fields**: Uses parallel dilated convolutions ($d \in [1, 3, 5, 7]$) to detect micro-nodules ($\le 5\text{ px}$) up to large solid masses ($>30\text{ mm}$).
6. **Non-Maximum Suppression (NMS)**: Eliminates duplicate detections with $\text{IoU} \ge 0.45$.
7. **Clinical Radiomics & Lung-RADS Triage**: Automatically calculates diameter in millimeters ($D_{\text{mm}} = D_{\text{px}} \times S_{\text{pixel}}$), maps anatomical pulmonary zones, and assigns Lung-RADS risk categories (Tiers 2, 3, 4A, 4B).

