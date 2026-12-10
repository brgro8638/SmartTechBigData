# ROI detection (C# / Avalonia)

Detects regions of interest with segmentation and morphology, then finds a query image
in them using SIFT, ORB or Shi-Tomasi features.

## Setup

1. Put the files in one folder (the one containing `RoiApp.csproj`).
2. Open the folder in VS Code. Install the **C# Dev Kit** extension if you don't have it.
3. Follow any prompts VS Code shows (install the .NET SDK, restore packages, create
   build assets). Needs .NET SDK 8 or newer.
4. Open a terminal (**Terminal → New Terminal**).

## Run

```bash
dotnet run
```

The first run downloads the packages, which takes a minute.

## Use

1. **Open image…** to load the scene.
2. Adjust segmentation, morphology and ROI settings and check each tab.
3. **Open query image…** to find an object in the scene (see the **Matching** tab).

## Troubleshooting

- **`dotnet` not found:** install the .NET SDK, then open a new terminal.
- **Windows: missing DLL at startup:** install the Visual C++ Redistributable
  (`winget install Microsoft.VCRedist.2015+.x64`).
- **Linux: `DllNotFoundException` for OpenCvSharpExtern:** install the system library named in the error.
