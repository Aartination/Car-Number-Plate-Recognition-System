# ANPR System (Camera Tracker)

This repository contains an ANPR (Automatic Number Plate Recognition) script using YOLO (Ultralytics) and EasyOCR.

Files changed/added:
- `main.py` - made CLI-friendly with `--video`, `--camera`, `--test-mode`, and `--force-cpu` options.
- `requirements.txt` - dependency list.

Quick setup & run (PowerShell on Windows):

1. Open PowerShell and change to the project folder:

```powershell
cd "d:\VS Code\Camera Tracker pLates"
```

2. Create & activate virtual environment:

```powershell
python -m venv .venv
. .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

3. Install dependencies. Note: Install `torch` separately for GPU support using the command from https://pytorch.org/get-started/locally/.

```powershell
pip install -r requirements.txt
# Example CPU-only torch (replace with proper command for your CUDA version if you have a GPU):
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

4. Run the program in test mode (no custom plate model required, EasyOCR forced to CPU):

```powershell
python main.py --test-mode
```

5. Run with a video file instead of a camera:

```powershell
python main.py --video "C:\path\to\video.mp4"
```

6. Force CPU-only (useful on machines without CUDA):

```powershell
python main.py --force-cpu
```

Notes & troubleshooting
- If you have a trained `license_plate_yolo.pt`, place it in the project root; `main.py` will use it unless `--test-mode` is set.
- If OpenCV windows don't appear, ensure you're running the script in a desktop session (not over an SSH/headless session) and that `opencv-python` (not headless) is installed.
- For EasyOCR GPU support, ensure `torch` is installed with CUDA support and that `--force-cpu` is not used.

If you want, I can also:
- Add a small `run_test.bat` to start in test-mode.
- Tweak `requirements.txt` to pin versions.
