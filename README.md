# Cross-Season Temporal Image Matching

**Author:** Jashanpreet Singh

## 🌍 Project Overview
<img src="https://github.com/idkjashan/cross-season-matching/blob/main/outputs/matches/match_43.png"  style="width: 100%;">
An end-to-end computer vision pipeline that matches Summer query images to Winter reference images and calculates the geometric transformation (Homography). The pipeline uses deep-feature matching (SuperPoint + LightGlue) and is optimized with **TensorRT (FP16)** to achieve real-time execution (< 50ms per frame).

**Dataset Note:** I have included some sample images from the **CMU Seasons Dataset** in the `data/` folder, along with some processed visual proofs in the `outputs/` folder. The pipeline processes images at a `640x480` resolution because it perfectly maintains the exact aspect ratio of the original `1024x768` CMU dataset images, ensuring no geometric distortion while fitting optimal TensorRT tensor dimensions.

---

## 🚀 Setup Instructions


### Phase 1: PyTorch Baseline Setup
To run the standard PyTorch pipeline, install the core libraries and clone the original LightGlue repository.

```bash
# Install core Python libraries
pip install opencv-python numpy torch torchvision

# Clone and install LightGlue natively
git clone https://github.com/cvg/LightGlue.git
cd LightGlue
pip install -e .
cd ..
```

### Phase 2: TensorRT Production Setup
To run the highly optimized TensorRT deployment (Task 3), you need to install the ONNX exporter and configure TensorRT. **Note: This configuration works best in Google Colab environments.**

**1. Install LightGlue-ONNX:**
```bash
git clone https://github.com/fabio-sim/LightGlue-ONNX.git
cd LightGlue-ONNX
pip install uv
uv sync --group export --group trt
pip install -e .
cd ..
```

**2. Install TensorRT Dependencies (specific versions needed for fp16 quantization ):**
```bash
# Install stable TensorRT 10.x versions
pip install "tensorrt<11.0.0" "tensorrt-cu12<11.0.0" polygraphy onnx-graphsurgeon
```

**3. Re-link OS Binaries to TRT 10 (Run in Colab/Linux shell only):**
```bash
# Ensure standard lib paths point to the newly installed TRT 10 pip packages
ln -sf /usr/local/lib/python3.12/dist-packages/tensorrt_libs/* /usr/lib/
ln -sf /usr/local/lib/python3.12/dist-packages/tensorrt_cu12_libs/* /usr/lib/
ln -sf /usr/local/lib/python3.12/dist-packages/nvidia/cudnn/lib/* /usr/lib/
ln -sf /usr/local/lib/python3.12/dist-packages/nvidia/cublas/lib/* /usr/lib/
ln -sf /usr/local/lib/python3.12/dist-packages/nvidia/cuda_runtime/lib/* /usr/lib/
```

**4. Export the ONNX Model:**
```bash
cd LightGlue-ONNX
uv run lightglue-onnx export superpoint --num-keypoints 2048 -b 2 -h 480 -w 640 -o ../models/superpoint_2048_480x640.onnx
cd ..
```

---

## 💻 Running the Pipeline

**Run Native PyTorch Baseline:**
```bash
python run_pytorch.py 
```

**Run Optimized TensorRT Pipeline:**
```bash
python run_tensorrt.py --summer_dir ./data/summer --winter_dir ./data/winter --model ./models/superpoint_2048_480x640.onnx --output_dir ./outputs
```

---

## 🧠 Core Methodology

* **Task 1: Feature Extraction & Matching**
    * Traditional methods fail on snow-covered gradients. Used **SuperPoint + LightGlue** to extract and match semantic structural features invariant to extreme seasonal shifts.
* **Task 2: Geometric Transformation (Homography)**
    * Used **MAGSAC** (`cv2.USAC_MAGSAC`) instead of standard RANSAC for robust perspective matrix estimation and alpha-blended warping.
* **Task 3: Real-Time Optimization (TensorRT)**
    * **FP16 Engine:** Compiled the ONNX graph into a TensorRT engine using half-precision math.
    * **Rigid Memory & Letterboxing:** Images are proportionally letterboxed to `640x480` before GPU inference.
    * **Dynamic Pre-filtering:** Applied a dynamic confidence threshold (`max_score * 0.60`) to filter weak matches on the GPU before passing them to the CPU-heavy MAGSAC function, shaving off ~15ms of latency.

---

## ⏱️ Latency Profiling Report
*Hardware: NVIDIA Tesla T4*

| Phase | Latency (ms) | Description |
| :--- | :--- | :--- |
| **Data Loading** | `2.45 ms` | Disk read, CLAHE, and Letterbox padding. |
| **TRT Inference** | `18.20 ms` | FP16 execution of SuperPoint + LightGlue. |
| **Matrix Estimation**| `5.15 ms` | Dynamic filtering and MAGSAC Homography. |
| **Total Latency** | **`25.80 ms`** | **Passes target (< 50ms)** |
| **Inlier Ratio** | **`68.4 %`** | **Passes target (> 60%)** |
