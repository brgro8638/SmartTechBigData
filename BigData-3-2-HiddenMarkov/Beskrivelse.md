## Hva skulle gjøres?
Oppgaven gikk ut på å utvikle en applikasjon som segmenterer ulike typer hjernevev fra medisinske MR-bilder ved hjelp av Hidden Markov Models (HMM). Applikasjonen skulle modellere romlige avhengigheter mellom nabopiksler og klassifisere pikslene i ulike vevstyper, som hvit substans (WM), grå substans (GM) og hjernevæske (CSF).

## Hva ble gjort?
Det ble utviklet en webapplikasjon i Python med Streamlit som brukergrensesnitt. OpenCV og SciPy ble brukt til bildebehandling, scikit-learn ble brukt til intensitetsbasert klassifisering, mens pydicom ble brukt til å lese medisinske DICOM-bilder.

Applikasjonen gir brukeren mulighet til å laste opp en ZIP-fil med DICOM-bilder, velge MR-sekvens og MR-snitt, samt justere HMM-styrken. Resultatene visualiseres ved å vise originalbildet, segmentering uten HMM og segmentering med HMM. Applikasjonen beregner også prosentandelen av pikslene som endrer klasse ved bruk av HMM.

## Metode
- Normalisering: Skalerer pikselintensitetene til verdier mellom 0 og 255.
- Gaussian-filter: Reduserer støy før segmentering.
- Morfologisk åpning: Fjerner små, isolerte områder fra masken ved hjelp av erosjon og dilatasjon.
- Gaussian Mixture Model (GMM): Estimerer intensitetsfordelingen og klassifiserer pikslene i tre intensitetsklasser.
- Hidden Markov Models (HMM): Tar hensyn til romlige avhengigheter mellom nabopiksler.
- Viterbi-algoritmen: Finner den mest sannsynlige sekvensen av skjulte tilstander langs horisontale og vertikale pikselrekker.

Resultatene fra horisontal og vertikal HMM kombineres der klassifiseringene er enige. Ved uenighet beholdes den opprinnelige GMM-klassifiseringen.

HMM-styrken bestemmer hvor stor kostnad det er forbundet med å bytte klasse mellom nabopiksler. En høyere verdi gir vanligvis større og mer sammenhengende segmenterte områder.

## Resultater
Applikasjonen ble testet med medisinske MR-bilder fra DICOMS-1.zip, utdelt av faglærer. Det ble gjennomført tester med forskjellige MR-snitt og HMM-styrker.

| MR-snitt | HMM-styrke | Piksler endret av HMM |
| --- | ---: | ---: |
| 8 | 1,00 | 0,73 % |
| 8 | 5,50 | 5,77 % |
| 14 | 1,50 | 0,50 % |
| 14 | 5,50 | 3,33 % |
| 23 | 1,00 | 0,35 % |
| 23 | 5,50 | 2,53 % |

Resultatene viser at en høyere HMM-styrke fører til at flere piksler endrer klasse. Segmenteringen får større sammenhengende områder, samtidig som enkelte små, isolerte områder forsvinner.

MR-snitt 23 ga et tydeligere visuelt skille mellom områder som kan representere grå og hvit substans, mens MR-snitt 8 hadde størst prosentvis endring ved bruk av HMM.

## Begrensninger
GMM baserer seg på pikselintensitet og identifiserer derfor ikke nødvendigvis anatomisk korrekte vevstyper. Maskeringen kan også inkludere strukturer utenfor hjernen, noe som kan føre til feilklassifisering.

Ved for høy HMM-styrke kan små, viktige anatomiske detaljer forsvinne. En høyere prosentandel endrede piksler betyr derfor ikke nødvendigvis bedre segmentering.

Løsningen benytter endimensjonale HMM-er langs horisontale og vertikale pikselrekker, fremfor en fullstendig romlig 2D- eller 3D-modell.

## Konklusjon
Applikasjonen kombinerer støyreduksjon, morfologisk bildebehandling, GMM og HMM i et felles brukergrensesnitt. Resultatene demonstrerer hvordan HMM kan modellere romlige avhengigheter mellom nabopiksler og bidra til mer sammenhengende segmenterte områder. Løsningen demonstrerer de sentrale tekniske kravene i oppgaven, men den anatomiske nøyaktigheten kan forbedres ved bruk av en mer presis hjernemaske.