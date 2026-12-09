## Feature Extraction and Matching
Applikasjonen er utviklet i Python med Streamlit og OpenCV for å demonstrere feature extraction, feature matching og segmentering av medisinske bilder, video og differensialbilder.

## Funksjonalitet
- Opplasting av DICOM-, PNG- og JPG-bilder.
- Feature extraction ved hjelp av SIFT.
- Feature matching ved hjelp av BFMatcher.
- Segmentering ved hjelp av Otsu thresholding.
- Identifisering og markering av Regions of Interest (ROI).
- Opplasting av video i MP4-, AVI- og MOV-format.
- Feature extraction og feature matching av videobilder og differensialbilder.
- Visning av antall detekterte nøkkelpunkter og matcher.

## Installasjon
Installer nødvendige biblioteker:
```bash
python -m pip install -r requirements.txt
```

## Kjøring 
Start applikasjonen:
```bash
python -m streamlit run feature_extraction.py
```

Velg "Medical images" eller "Video" i sidemenyen og last opp ønskede filer.

## Testmateriale
Applikasjonen ble testet med medisinske DICOM-bilder fra faglærer og testvideoen vtest.avi fra OpenCV.

Testvideo: https://github.com/opencv/opencv/raw/4.x/samples/data/vtest.avi
