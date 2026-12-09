## Hidden Markov Models - Brain MRI Segmentation
Applikasjonen demonstrerer segmentering av medisinske MR-bilder ved hjelp av Gaussian Mixture Model (GMM) og Hidden Markov Models (HMM). Applikasjonen er utviklet i Python med Streamlit som brukergrensesnitt.

## Funksjonalitet
- Opplasting av ZIP-fil med DICOM-bilder.
- Valg av MR-sekvens og MR-snitt.
- Støyreduksjon med Gaussian-filter.
- Morfologisk bildebehandling.
- Segmentering med GMM og HMM.
- Justering av HMM-styrke.
- Visualisering av originalbilder og segmentering med og uten HMM.
- Beregning av prosentandel piksler som endrer klasse ved bruk av HMM.

## Installasjon
Installer nødvendige biblioteker:
```bash
pip install -r requirements.txt
```

## Oppstart
Start applikasjonen:
```bash
python -m streamlit run HMM.py
```

## Bruk
1. Last opp DICOMS-1.zip.
2. Velg ønsket MR-sekvens.
3. Velg ønsket MR-snitt.
4. Juster HMM neighbor strength.
5. Trykk på Run Segmentation.
6. Sammenlign segmenteringen med og uten HMM.

## Fargekoder
- Blå: Lav intensitet - mulig hjernevæske (CSF).
- Grønn: Middels intensitet - mulig grå substans (GM).
- Gul: Høy intensitet - mulig hvit substans (WM).
- Svart: Bakgrunn.

## Anbefalte testverdier
| MRI slice | HMM neighbor strength |
| --- | --- |
| 23 | 1,00 |
| 23 | 5,50 |
| 14 | 1,50 |
| 14 | 5,50 |
| 8 | 1,00 |
| 8 | 5,50 |

## Datasett
Applikasjonen ble testet med medisinske DICOM-bilder fra DICOMS-1.zip, utdelt av faglærer.