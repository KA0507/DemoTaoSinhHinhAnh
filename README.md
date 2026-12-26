# Virtual Try-On Multi-Model Demo Arena (Group 8)

Ứng dụng web demo trực quan cho đề tài **Virtual Try-On Technology (Group 8 — Đại học Bách khoa Hà Nội)**, cho phép tải lên **ảnh người mẫu** và **ảnh trang phục phẳng (flat-lay)** rồi chạy suy luận đồng bộ qua **3 mô hình thử đồ ảo đã huấn luyện** trên cùng chuẩn tiền xử lý `512 × 384`, hiển thị song song kết quả từng mô hình kèm tốc độ, peak VRAM, thanh trượt so sánh trước/sau và toàn bộ bản đồ tiền xử lý trung gian.

---

## 1. Tổng quan 3 mô hình tích hợp

| Mô hình | Họ kiến trúc | Trọng số đã huấn luyện | Đặc điểm nổi bật | Hiệu năng đo thực tế (RTX 3060 12 GB, BF16) |
|---|---|---|---|---|
| **GP-VTON (Scratch)** | GAN 2 giai đoạn (`AFWM` Warper → `ResUNet` Generator) | 125,3M tham số (train từ đầu, 1 bộ chung cho 4 nhóm) | Tốc độ phần core cực nhanh | ~1,9–2,1 s/ảnh · 3,84 GB VRAM |
| **CatVTON (LoRA v3)** | Latent Diffusion (`SD 1.5 Inpainting` + `CatVTON Mix`) | 4 adapter LoRA chuyên biệt (rank 8, scale hiệu chuẩn `0.5`) | Cân bằng chất lượng – tốc độ, bảo toàn vùng ngoài tuyệt đối (`Outside L1 ≈ 0`) | ~9,5 s/ảnh · 2,40 GB VRAM |
| **FASHN VTON v1.5 (LoRA)** | Pixel-Space MMDiT + Rectified Flow Matching (không dùng VAE) | 6,55M LoRA (rank 16, step `37.800`) trên base 972M | Chất lượng ảnh, chữ in và họa tiết sắc nét nhất | ~14,8 s/ảnh · 2,27 GB VRAM |

> **Pipeline tiền xử lý dùng chung (~5,4 s cho cả 3 mô hình):** chuẩn hóa khung `512 × 384` (tự động giữ tỷ lệ không méo hình), tự nhận diện vùng thay đồ (**Agnostic Mask**) bằng `SegFormer-B2-clothes` + `ViTPose`, tách nền trang phục (`Cloth Mask`), **DensePose R50-FPN TorchScript** (chạy trực tiếp trên Windows không cần biên dịch Detectron2/CuPy), dựng **Human Parsing 29 lớp** & **Garment Parsing 3 phần** cho GP-VTON, và **DWPose grayscale** cho FASHN v1.5.

---

## 2. Yêu cầu hệ thống

- **Hệ điều hành:** Windows 10/11 (64-bit) hoặc Linux (Ubuntu 20.04+).
- **Python:** **3.10 – 3.12** (khuyến nghị **Python 3.12**). Kiểm tra bằng `python --version`.
- **Git:** đã cài và có trong `PATH` (`git --version`).
- **GPU NVIDIA (khuyến nghị mạnh):**
  - Tối thiểu **6 GB VRAM** (8–12 GB trở lên càng thoải mái; các mô hình chạy lần lượt và giải phóng VRAM sau mỗi mô hình).
  - Driver NVIDIA hỗ trợ **CUDA 12.4+** (kiểm tra bằng `nvidia-smi`).
  - GPU kiến trúc **Ampere trở lên** (RTX 30xx / 40xx, A100, L4) hỗ trợ native **BF16** giúp FASHN v1.5 chạy nhanh gấp ~5 lần so với GPU đời cũ (như Tesla T4).
- **Dung lượng ổ đĩa trống:** tối thiểu **15 GB** (gồm ~5 GB môi trường `.venv` + ~5,5 GB base weights tải từ Hugging Face + ~0,6 GB checkpoint huấn luyện).
- **Kết nối Internet:** cần ở lần cài đặt đầu tiên để tải thư viện Python, clone 2 repo gốc (`GP-VTON`, `fashn-vton-1.5`) và tải base weights từ Hugging Face. Sau khi cài xong, demo chạy **100% offline/local**.

---

## 3. Hướng dẫn cài đặt trên máy mới (từ A → Z)

### Bước 1: Clone repository

```bash
git clone https://github.com/KA0507/DemoTaoSinhHinhAnh.git
cd DemoTaoSinhHinhAnh
```

### Bước 2: Cài đặt môi trường, vendor repos và tải base weights

#### Cách A — Tự động bằng 1 lệnh (Khuyên dùng)

**Trên Windows (PowerShell):**
```powershell
# Nếu máy báo lỗi chặn chạy script PowerShell, mở quyền tạm thời cho phiên hiện tại:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# Chạy cài đặt toàn bộ (tạo .venv, cài PyTorch CUDA 12.4, clone & patch GP-VTON/FASHN, tải 8 base weights):
.\setup.ps1
```

**Trên Linux / Ubuntu (Bash):**
```bash
chmod +x setup.sh run_demo.sh
./setup.sh
```

> **Lưu ý về phiên bản CUDA:** Script mặc định cài `torch==2.6.0 torchvision==0.21.0` bản **CUDA 12.4 (`cu124`)**, tương thích tốt với driver CUDA 12.4 / 12.6 / 12.8. Nếu máy có driver CUDA 11.8 hoặc 12.6, có thể truyền tham số:
> ```powershell
> .\setup.ps1 -TorchIndexUrl "https://download.pytorch.org/whl/cu118"
> ```

#### Cách B — Cài đặt thủ công từng bước (nếu muốn tự kiểm soát)

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Cài PyTorch CUDA trước
pip install --upgrade pip
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 3. Cài các thư viện phụ thuộc
pip install -r requirements.txt

# 4. Clone đúng commit gốc & tự động patch GP-VTON (thay CuPy bằng PyTorch thuần FP32) + FASHN v1.5
python scripts/setup_vendor.py
pip install --no-deps -e vendor/fashn-vton-1.5
pip install --no-deps fashn-human-parser==0.1.1

# 5. Tải & kiểm tra SHA-256 toàn bộ 8 base weights vào thư mục ./models/
python scripts/download_models.py
```

### Bước 3: Đặt 3 bộ trọng số đã huấn luyện (Trained Checkpoints)

Do các file trọng số huấn luyện của nhóm có dung lượng lớn (~600 MB) nên **không lưu trên GitHub**. Bạn cần copy 3 thư mục trọng số đã huấn luyện của nhóm vào đúng cấu trúc sau:

#### Cách 1 (Khuyên dùng — không cần sửa config)
Đặt trực tiếp vào thư mục `checkpoints/` nằm ngay trong project:

```text
DemoTaoSinhHinhAnh/
└── checkpoints/
    ├── gp_vton/
    │   ├── warp_best.pth                              (~337 MB)
    │   └── gen_best.pth                               (~187 MB)
    │
    ├── runs/
    │   ├── catvton-v3-mens-upperwear/
    │   │   ├── best.json
    │   │   ├── calibration.json
    │   │   └── checkpoints/step-0002700-89aa4b42/unet_lora.safetensors
    │   ├── catvton-v3-mens-lowerwear/
    │   │   ├── best.json
    │   │   ├── calibration.json
    │   │   └── checkpoints/step-0003600-14a809bb/unet_lora.safetensors
    │   ├── catvton-v3-womens-upperwear/
    │   │   ├── best.json
    │   │   ├── calibration.json
    │   │   └── checkpoints/step-0002700-9ce097d4/unet_lora.safetensors
    │   └── catvton-v3-womens-lowerwear/
    │       ├── best.json
    │       ├── calibration.json
    │       └── checkpoints/step-0002700-09f1f8fa/unet_lora.safetensors
    │
    └── fashn_v15/
        ├── best_adapter.safetensors                   (~25 MB)
        └── best_adapter.json
```

#### Cách 2 — Trỏ tới đường dẫn có sẵn ở bất kỳ ổ đĩa nào bằng file `.env`
Copy file `.env.example` thành `.env` rồi bỏ dấu `#` và điền đường dẫn thực tế trên máy bạn:

```env
VTON_GPVTON_CKPT=D:\VTON_Weights\gp vton
VTON_CATVTON_RUNS=D:\VTON_Weights\runs
VTON_FASHN_ADAPTER=D:\VTON_Weights\FASHN_v15_best_model_step37800
```

> Ngoài ra, hệ thống cũng tự động kiểm tra thư mục `Downloads` của người dùng (`~/Downloads/gp vton`, `~/Downloads/runs`, `~/Downloads/FASHN_v15_best_model_step37800...`) theo thứ tự ưu tiên: **Biến môi trường / `.env` → `./checkpoints/` → `~/Downloads/`**.

### Bước 4: Kiểm tra xác nhận toàn bộ tài nguyên đã sẵn sàng

Chạy lệnh sau để kiểm tra CUDA, đường dẫn checkpoint và trạng thái toàn bộ 8 base models + 3 trained checkpoints:

```powershell
.\.venv\Scripts\python.exe -c "import json, torch; from app.config import check_all_assets, GPVTON_CKPT_ROOT, CATVTON_RUNS_ROOT, FASHN_ADAPTER_ROOT; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); print('GP-VTON:', GPVTON_CKPT_ROOT); print('CatVTON:', CATVTON_RUNS_ROOT); print('FASHN  :', FASHN_ADAPTER_ROOT); print(json.dumps(check_all_assets(), indent=2))"
```

Kết quả chuẩn khi sẵn sàng chạy (toàn bộ phải là `true`):
```json
{
  "preprocessing": {
    "segformer": true,
    "vitpose": true,
    "densepose": true,
    "dwpose": true
  },
  "models": {
    "gpvton": true,
    "catvton": true,
    "fashn": true
  }
}
```

### Bước 5: Khởi chạy Web Demo

**Windows:**
```powershell
.\run_demo.ps1
```

**Linux:**
```bash
./run_demo.sh
```

Hoặc chạy trực tiếp bằng Python (có thể đổi cổng hoặc mở cho máy khác trong cùng mạng LAN):
```powershell
.\.venv\Scripts\python.exe main.py --host 127.0.0.1 --port 8000
# Mở trong mạng LAN:
.\.venv\Scripts\python.exe main.py --host 0.0.0.0 --port 8000
```

Mở trình duyệt và truy cập: **http://127.0.0.1:8000**

---

## 4. Hướng dẫn sử dụng Web Demo

Giao diện gồm 3 tab chính:

1. **Phòng thử đồ:**
   - **Mẫu demo nhanh:** Đã đi kèm sẵn 4 cặp ảnh unpaired (`Áo nam`, `Áo nữ`, `Quần nam`, `Quần nữ`) trong thư mục `samples/` để bấm chạy thử ngay mà không cần tìm ảnh.
   - **Tải ảnh riêng:** Kéo thả hoặc chọn ảnh người mẫu (khuyến nghị 1 người, tỷ lệ 3:4) và ảnh trang phục phẳng (flat-lay, nền sáng), sau đó chọn đúng danh mục (`Áo nam` / `Áo nữ` / `Quần nam` / `Quần nữ`).
   - **Vùng thay trang phục (tùy chọn):** Mặc định AI tự nhận diện vùng áo/quần bằng SegFormer + ViTPose. Bạn có thể mở mục *Vùng thay trang phục* để vẽ tay bằng cọ hoặc tải mask trắng-đen thủ công.
   - **Chọn mô hình & chạy:** Tích chọn 1, 2 hoặc cả 3 mô hình rồi bấm **Chạy thử đồ qua các mô hình ✦**. Ảnh đầu ra từng mô hình sẽ xuất hiện ngay khi mô hình đó hoàn tất kèm thời gian chạy và peak VRAM.
   - **So sánh & Tải xuống:**
     - Bấm **So sánh thanh trượt** (hoặc click trực tiếp vào bất kỳ ảnh kết quả nào) để kéo thanh trượt so sánh *Ảnh gốc vs Mô hình* hoặc *Mô hình A vs Mô hình B*.
     - Bấm **Tải ảnh ghép 5 cột** để tải về ảnh đối chiếu tổng hợp `comparison.png`.
     - Mở mục **Đầu ra trung gian tiền xử lý** để xem Agnostic Mask, Cloth Mask, DensePose I-map, Human Parsing 29 lớp, Garment Parsing 3 phần, DWPose Skeleton và GP-VTON Warped Cloth.
2. **So sánh & Benchmark:** Hiển thị bảng kết quả định lượng trên 1.200 mẫu test (Slide 41), tóm tắt kiến trúc & hàm mất mát 3 mô hình và danh sách thành viên Group 8.
3. **Lịch sử:** Lưu toàn bộ các lượt chạy đã thực hiện trong `outputs/runs/` để mở lại tức thì khi thuyết trình.

---

## 5. Danh sách Base Weights tải tự động (`scripts/download_models.py`)

| Thành phần | Repo Hugging Face | Mục đích | Thư mục lưu |
|---|---|---|---|
| SegFormer-B2-clothes | `mattmdjaga/segformer_b2_clothes` | Phân vùng cơ thể ATR-18 (dùng chung) | `models/segformer` |
| ViTPose-base-simple | `usyd-community/vitpose-base-simple` | Keypoints COCO-17 → Auto-mask & BODY_25 | `models/vitpose` |
| DensePose R50-FPN | `LayerNorm/DensePose-TorchScript-with-hint-image` | DensePose I-map 0–24 (không cần Detectron2) | `models/densepose` |
| DWPose ONNX | `fashn-ai/DWPose` | Skeleton grayscale cho FASHN v1.5 | `models/dwpose` |
| SD 1.5 Inpainting UNet | `stable-diffusion-v1-5/stable-diffusion-inpainting` | Backbone UNet FP16 + DDIM Scheduler (CatVTON) | `models/sd15-inpainting` |
| CatVTON Mix Attention | `zhengchong/CatVTON` | Attention weights (`mix-48k-1024`) | `models/catvton` |
| SD VAE ft-MSE | `stabilityai/sd-vae-ft-mse` | VAE encoder/decoder cho CatVTON | `models/vae-mse` |
| FASHN VTON v1.5 Base | `fashn-ai/fashn-vton-1.5` | Base MMDiT 972M (đúng revision lúc train) | `models/fashn-v15` |

---

## 6. Cấu trúc thư mục dự án

```text
DemoTaoSinhHinhAnh/
├── app/
│   ├── config.py                  # Cấu hình đường dẫn, auto-discovery checkpoint, dữ liệu benchmark
│   ├── preprocessing.py           # Pipeline tiền xử lý dùng chung (SegFormer, ViTPose, DensePose, DWPose)
│   ├── pipeline.py                # Điều phối chạy lần lượt 3 mô hình & tạo ảnh ghép 5 cột
│   ├── worker.py                  # GPU worker subprocess tách biệt (tự giải phóng VRAM sau mỗi lượt)
│   ├── server.py                  # FastAPI backend & REST API
│   └── runners/
│       ├── gpvton_runner.py       # Runner GP-VTON (AFWM Warper + ResUNet Generator, pure PyTorch/OpenCV)
│       ├── catvton_runner.py      # Runner CatVTON (SD1.5 + Mix Attention + FP32 LoRA fusion)
│       └── fashn_runner.py        # Runner FASHN VTON v1.5 (MMDiT + 64 lớp LoRALinear + Flow Matching)
├── static/
│   ├── index.html                 # Giao diện web 3 tab + modal thanh trượt so sánh
│   ├── style.css                  # CSS responsive
│   └── app.js                     # Polling tiến độ live, canvas vẽ mask, lịch sử
├── scripts/
│   ├── setup_vendor.py            # Clone & patch GP-VTON + FASHN v1.5 tự động
│   ├── download_models.py         # Tải & xác minh SHA-256 8 bộ base weights
│   └── generate_slide_images.py   # Script tái tạo ảnh đánh giá định tính từ tập test chuẩn
├── samples/                       # 4 cặp ảnh demo sẵn (Áo nam/nữ, Quần nam/nữ)
├── checkpoints/                   # Đặt 3 bộ trọng số đã huấn luyện tại đây (không đẩy lên Git)
├── main.py                        # Điểm khởi chạy Uvicorn server
├── requirements.txt               # Danh sách thư viện Python đã kiểm thử
├── setup.ps1 / setup.sh           # Script cài đặt 1 lệnh (Windows / Linux)
├── run_demo.ps1 / run_demo.sh     # Script khởi chạy demo (Windows / Linux)
└── .env.example                   # Mẫu cấu hình đường dẫn checkpoint tùy chỉnh
```

---

## 7. Khắc phục sự cố thường gặp (Troubleshooting)

- **Lỗi PowerShell `running scripts is disabled on this system`:**
  Chạy `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` trước khi chạy `.\setup.ps1` hoặc `.\run_demo.ps1`.
- **Chấm đỏ (thiếu checkpoint) cạnh tên mô hình trên giao diện:**
  Chạy lại lệnh kiểm tra ở **Bước 4** để xem chính xác thành phần nào đang `false`, sau đó kiểm tra lại cấu trúc thư mục trong `checkpoints/` hoặc đường dẫn trong `.env`.
- **Lỗi `CUDA available: False` dù máy có GPU NVIDIA:**
  Kiểm tra `nvidia-smi` để xem phiên bản CUDA tối đa mà driver hỗ trợ, sau đó cài lại đúng wheel PyTorch tương thích:
  ```powershell
  .\.venv\Scripts\python.exe -m pip install --force-reinstall torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  ```
- **GPU ít VRAM (4–6 GB) bị tràn bộ nhớ (CUDA OOM):**
  - Giữ **CatVTON Độ phân giải** ở mức `512 × 384 (Chuẩn so sánh)` thay vì `1024 × 768`.
  - Chạy từng mô hình một bằng cách bỏ tích 2 mô hình còn lại.
- **Cổng `8000` đang bị chương trình khác sử dụng:**
  Chạy với cổng khác: `.\.venv\Scripts\python.exe main.py --host 127.0.0.1 --port 8080`.
- **Không muốn đầy ổ `C:` khi tải model:**
  Toàn bộ cache (`HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`) và `models/` đều được script tự động đặt ngay trong thư mục project thay vì ổ `C:`.

---

## 8. Thành viên thực hiện — Group 8

| Họ và tên | MSSV | Nhiệm vụ chính |
|---|---|---|
| Bùi Kỳ Anh | 20250793E | Tiền xử lý dữ liệu, so sánh mô hình, xây dựng Demo |
| Vũ Hải Đăng | 20250747E | Fine-tune FASHN VTON v1.5 (LoRA) |
| Nguyễn Sơn Long | 20260265E | Huấn luyện HR-VITON |
| Nguyễn Quốc Tiến | 20251242E | Fine-tune CatVTON (LoRA v3) |
| Nguyễn Cảnh Toàn | 20260267E | Huấn luyện GP-VTON |
