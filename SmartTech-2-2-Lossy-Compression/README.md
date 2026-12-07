[README.md](https://github.com/user-attachments/files/35979026/README.md)
# Lossy Compression - DCT & Quantization

## Om prosjektet
Dette prosjektet demonstrerer tapsbasert bildekomprimering
ved hjelp av DCT (Discrete Cosine Transform) og kvantisering.

Applikasjonen er utviklet i Python med Streamlit og viser
hvordan fjerning av ulike frekvenser påvirker bildekvaliteten.

## Funksjonalitet
- Opplasting av JPG-, JPEG- og PNG-bilder.
- Konvertering til gråtoner.
- Behandling av bildet i 8 x 8 pikselblokker.
- DCT, kvantisering og invers DCT.
- Tre forskjellige komprimeringsscenarioer.
- Visning av originalbildet og rekonstruerte bilder.
- Beregning av PSNR for hvert scenario.

## Komprimeringsscenarioer
- Scenario A: Fjerner høye frekvenser
- Scenario B: Fjerner lave frekvenser
- Scenario C: Fjerner høye og lave frekvenser,
og beholder mellomfrekvensene.

Det brukes tre egendefinerte frekvensmasker kombinert
med et fast kvantiseringstrinn på 10.

## Teknologi
- Python
- Streamlit
- NumPy
- Pillow
- SciPy

## Installasjon
Installer nødvendige biblioteker:
    python -m pip install -r requirements.txt

Start applikasjonen:
    python -m streamlit run Lossy_comp.py

Åpne http://localhost:8501 i nettleseren.

## Resultater
Applikasjonen er testet med medisinske bilder for å undersøke hvordan ulike frekvenser påvirker bildekvaliteten.

PSNR brukes til å måle forskjellen mellom originalbildet og de rekonstruerte bildene. En høyere PSNR-verdi indikerer mindre avvik fra originalbildet.

## Begrensninger
Applikasjonen demonstrerer DCT-basert tapskomprimering, men inkluderer ikke entropikoding eller beregning av faktisk komprimert filstørrelse.
