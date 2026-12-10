# Clustering & 3D Visualization
Denne applikasjonen demonstrerer clustering, segmentering og 3D-visualisering av medisinske DICOM-bilder.

Applikasjonen er utviklet i Python med PyQt6, SimpleITK, scikit-learn og PyVista.

## Funksjonalitet
- Innlasting av medisinske DICOM-serier.
- Clustering med KMeans, DBSCAN, WARD og BIRCH.
- Segmentering basert på intensitetsverdier.
- Automatisk generering av 3D-modeller.
- Rotering og zooming av 3D-modeller.
- Visning av segmentering sammen med originalbildet.
- Justering av intensitetsgrenser (Color Limit Low/High).
- Generering og visualisering av differansebilder.
- Visning av statistikk for clustering-resultatene.

## Installasjon
Installer nødvendige biblioteker:
```bash
pip install -r requirements.txt
```

## Kjøring
```bash
python Dicom.py
```

## Bruk
1. Start applikasjonen.
2. Velg "Load DICOM Series" og velg en mappe med DICOM-filer.
3. Juster intensitetsgrensene ved behov.
4. Velg clustering-algoritme og ønsket antall clusters.
5. Trykk på "Run Clustering".
6. Velg hvilket cluster som skal visualiseres.
7. Aktiver "Overlay original image" for å vise segmenteringen sammen med originalbildet.
8. For å sammenligne to bildesett, velg "Load Comparison Series" og deretter "Show Difference".

Merk at DBSCAN bestemmer antall clusters automatisk.