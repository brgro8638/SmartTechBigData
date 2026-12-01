# Generative AI Enhancement for Medical Imaging

Applikasjonen bruker Real-ESRGAN til å forbedre oppløsningen på medisinske bilder ved hjelp av generativ AI og Super-Resolution.

## Installasjon

1. Installer nødvendige Python-biblioteker:

   `python -m pip install -r requirements.txt`

2. Last ned Real-ESRGAN for Windows:

   https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip

3. Pakk ut ZIP-filen og plasser `realesrgan-ncnn-vulkan.exe` og `models`-mappen sammen med `medical_ai.py`. Behold eventuelle nødvendige DLL-filer sammen med programfilen.

## Kjør applikasjonen

`python -m streamlit run medical_ai.py`

## Funksjonalitet

- Opplasting av medisinske bilder.
- AI-basert oppskalering med faktor 4.
- Sammenligning av originalbildet og det AI-forbedrede bildet.
- Visning av oppløsning før og etter.
- Nedlasting av resultatet.

## Begrensninger

Real-ESRGAN er ikke spesifikt trent på medisinske bilder og kan generere kunstige detaljer eller fjerne eksisterende anatomiske detaljer. Applikasjonen er ikke beregnet for diagnostisering.