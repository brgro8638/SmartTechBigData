# Differential Video Codec

This app is a simple video codec that compresses a video by storing only the differences between consecutive frames. It chooses for each frame whether to code it as an I frame (stored in full), a D frame (thresholded pixel difference to the previous frame), or a P frame (block-based motion vectors plus a thresholded residual), based on motion statistics of the difference frame. A small GUI lets you pick a video, choose how many frames to use, run the codec, and browse the results: compression ratio, quality (PSNR), frame types, motion vectors, and reconstructed frames.

## Files

These files must be in the same folder.

- `app.py`: 
- `codec.py`: 
- `requirements.txt`: 

## Setup (virtual environment)

Create the virtual environment:

```
python -m venv venv
```

Activate it:

- Windows (PowerShell): `venv\Scripts\Activate.ps1`
- Windows (cmd): `venv\Scripts\activate.bat`
- macOS / Linux: `source venv/bin/activate`

Install the dependencies:

```
pip install -r requirements.txt
```

## Running the GUI

```
python app.py
```

This opens the app in your browser. (`streamlit run app.py` works too.) On the first launch, Streamlit may ask for an email in the terminal; just press Enter.

In the sidebar:

1. Choose a video: upload a file, enter a path on your computer, or use the built-in synthetic demo clip.
2. Choose the number of frames, or tick "Use the whole video".
3. Optionally adjust the codec settings (threshold, block size, search range).
4. Press **Run codec**, then browse the result tabs.

The threshold sweep and the block size / search range study re-encode the video several times. Turn them off for long videos.

## Notes

- Videos are converted to grayscale and resized to 160x128 before coding, so the compression ratio refers to that reduced video.
