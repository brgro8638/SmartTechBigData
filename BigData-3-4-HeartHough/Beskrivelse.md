## Hva skulle gjøres?
Oppgaven gikk ut på å utvikle en applikasjon som automatisk detekterer sentrum av hjertet i medisinske bilder fra Herzinfarkt ved hjelp av Hough Transform for sirkler. Applikasjonen skulle automatisk finne den beste sirkelen, håndtere bilder hvor deteksjonen ikke fungerer tilfredsstillende, samt visualisere resultatene.

Videre skulle det undersøkes om bruk av Hough Transform for ellipser kunne forbedre resultatene sammenlignet med sirkeldetektering.

## Hva ble gjort?
Det ble utviklet en webapplikasjon i Python med Streamlit som brukergrensesnitt. OpenCV og NumPy ble brukt til bildebehandling, deteksjon og matematiske beregninger.

Applikasjonen gir brukeren mulighet til å laste opp et bilde og gjennomføre automatisk sirkel- og ellipsedeteksjon. Resultatene visualiseres ved å vise originalbildet, det filtrerte bildet, kantbildet og resultatene fra begge deteksjonsmetodene.

Den detekterte sirkelen og ellipsen markeres med grønt, mens sentrumspunktene markeres med rødt. Applikasjonen beregner også kantstøtte og avstanden mellom de detekterte sentrumspunktene.

## Metode 
- Gråtonekonvertering: Konverterer bilder til gråtoner før videre bildebehandling.
- Skalering: Endrer bildestørrelsen til 400 x 400 piksler for å benytte samme koordinatsystem på alle bildene.
- CLAHE: Forbedrer lokal kontrast og gjør detaljer i bildet tydeligere.
- Gaussian Blur: Reduserer støy før kantdeteksjon.
- Canny Edge Detection: Identifiserer kanter basert på endringer i pikselintensitet.
- HoughCircles: Detekterer mulige sirkler i bildet ved hjelp av Hough Transform.
- Hough-lignende parametersøk: Tester ellipser med forskjellige sentrumspunkter, størrelser, akseforhold og rotasjonsvinkler.
- Distance Transform: Beregner avstanden til nærmeste registrerte kant.
- Kantstøtte (edge support): Beregner andelen undersøkte punkter langs sirkelen eller ellipsen som ligger nær en registrert kant.
- Euklidsk avstand: Beregner avstanden mellom sentrumspunktene til sirkelen og ellipsen.

Sirkeldetekteringen benytter tre forskjellige terskelverdier (35, 25 og 18). Dersom ingen sirkel blir detektert ved den første terskelverdien, benyttes en lavere verdi. Sirkelen med sentrum nærmest et forhåndsdefinert punkt i bildet velges.

Ellipsedeteksjonen undersøker forskjellige ellipseparametere og velger ellipsen med høyest kantstøtte.

For å håndtere usikre deteksjoner gir applikasjonen en advarsel dersom sirkelens kantstøtte er under 50 %. Dersom ingen sirkel blir detektert, kan ellipsedeteksjonen fortsatt gjennomføres ved å undersøke et større område av bildet.

## Resultater
Applikasjonen ble testet med fire medisinske bilder fra Herzinfarkt, utdelt av faglærer.
| Bilde | Kantstøtte sirkel | Kantstøtte ellipse |
| --- | ---: | ---: |
| original | 90,8 % | 99,2 % |
| findthecenter | 90,8 % | 99,2 % |
| result 6 | 35,8 % | 100,0 % |
| result 5 | 40,0 % | 78,3 % |

Resultatene viser at både sirkel- og ellipsedeteksjonen fungerer godt på de to første bildene. Ellipsen gir en bedre visuell tilpasning til hjertets form og har høyere kantstøtte enn sirkelen.

På de to siste bildene detekteres feil strukturer. Sirkelens kantstøtte er under 50 % på begge bildene, noe som fører til at applikasjonen viser en advarsel.

På result 6 oppnår ellipsen en kantstøtte på 100 %, til tross for at ellipsen er feilplassert. Dette viser at høy kantstøtte ikke nødvendigvis betyr at deteksjonen er anatomisk korrekt.

## Begrensninger
Hough Transform baserer seg på geometriske former og kantinformasjon, og kan derfor detektere andre strukturer enn selve hjertet.

Valg av sirkel baserer seg delvis på et forhåndsdefinert punkt i bildet. Dette kan føre til feilaktige deteksjoner dersom hjertets plassering varierer mellom bildene.

Grensen på 50 % kantstøtte er valgt basert på testresultatene og vil ikke nødvendigvis identifisere alle feilaktige deteksjoner.

Ellipsedeteksjonen benytter et forenklet Hough-lignende parametersøk med kantbasert skåring, fremfor en klassisk ellipse-Hough-transformasjon med parameterakkumulator.

Det er ikke benyttet manuelt annoterte sentrumspunkter som fasit. Kantstøtte og visuell vurdering benyttes derfor til å sammenligne resultatene, fremfor å beregne den faktiske deteksjonsnøyaktigheten.

En mulig forbedring ville vært å kombinere Hough Transform med segmentering for å isolere hjerteområdet før deteksjon.

## Konklusjon
Applikasjonen kombinerer kontrastforbedring, støyreduksjon, kantdeteksjon, Hough Transform for sirkler og et Hough-lignende parametersøk for ellipser i et felles brukergrensesnitt.

Resultatene demonstrerer hvordan ellipser kan gi en bedre visuell tilpasning enn sirkler ved deteksjon av hjertet. Applikasjonen inneholder også enkel feilhåndtering som varsler brukeren ved lav kantstøtte for sirkelen.

Løsningen fungerer godt på de originale bildene, men den anatomiske nøyaktigheten kan forbedres ved å isolere hjerteområdet før deteksjon.