# ROI detection (Python / PySide6)

Detects regions of interest with segmentation and morphology, then finds a query image
in them using SIFT, ORB or Shi-Tomasi features.

## Setup

1. Put the files (`app.py`, `pipeline.py`, `requirements.txt`) in one folder.
2. Open the folder in VS Code and open a terminal (**Terminal → New Terminal**).
3. Create and activate a virtual environment:

   ```bash
   # Linux / macOS
   python3 -m venv .venv
   source .venv/bin/activate

   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

4. Install the requirements:

   ```bash
   pip install -r requirements.txt
   ```

## Run

```bash
python app.py
```

## Use

1. **Open image…** to load the scene.
2. Adjust segmentation, morphology and ROI settings and check each tab.
3. **Open query image…** to find an object in the scene (see the **Matching** tab).

## Troubleshooting

- **Linux: "Could not load the Qt platform plugin xcb":** `sudo apt install libxcb-cursor0`
- **Windows: scripts are disabled:** run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or use `.venv\Scripts\activate.bat` in cmd.
