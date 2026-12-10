## Heart Detection - Hough Transform
Applikasjonen benytter Hough Transform for å automatisk detektere sentrum av hjertet i medisinske bilder. Applikasjonen er utviklet i Python med Streamlit og OpenCV.

HoughCircles benyttes til sirkeldeteksjon, mens et Hough-lignende parametersøk benyttes til ellipsedeteksjon. Resultatene visualiseres og sammenlignes ved hjelp av kantstøtte og avstanden mellom de detekterte sentrumspunktene.

## Funksjonalitet
- Opplasting av medisinske bilder.
- Preprocessing med CLAHE, Gaussian Blur og Canny Edge Detection.
- Automatisk sirkeldeteksjon med Hough Transform.
- Ellipsedeteksjon med Hough-lignende parametersøk.
- Visualisering av detekterte sirkler, ellipser og sentrumspunkter.
- Beregning og sammenligning av kantstøtte.
- Beregning av avstanden mellom de detekterte sentrumspunktene.
- Advarsel ved lav kantstøtte for sirkelen.

## Installasjon
Installer nødvendige biblioteker:
```bash
pip install -r requirements.txt
```

## Oppstart
Start applikasjonen:
```bash
python -m streamlit run heart_hough.py
```

## Bruk
1. Start applikasjonen.
2. Last opp et bilde.
3. Trykk på Run detection.
4. Undersøk resultatene fra sirkel- og ellipsedeteksjonen.
5. Sammenlign kantstøtte og avstanden mellom sentrumspunktene.

## Begrensninger
Resultatene påvirkes av bildekvalitet, støy og mengden kanter i bildet. Høy kantstøtte betyr ikke nødvendigvis at riktig anatomisk struktur er detektert.

Ellipsedeteksjonen benytter et forenklet Hough-lignende parametersøk fremfor en klassisk ellipse-Hough-transformasjon.