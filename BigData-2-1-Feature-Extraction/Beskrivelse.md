## Hva skulle gjøres?
Oppgaven gikk ut på å utvikle en applikasjon som demonstrerer feature extraction og feature matching ved bruk av medisinske bilder, video og differensialbilder. Applikasjonen skulle også kombinere feature extraction med clustering og/eller segmentering for å identifisere interessante områder (ROI).

## Hva ble gjort?
Det ble utviklet en webapplikasjon i Python med Streamlit som brukergrensesnitt. OpenCV ble brukt til bildebehandling, feature extraction, feature matching og segmentering, mens pydicom ble brukt til å lese medisinske DICOM-bilder.

Applikasjonen gir brukeren mulighet til å laste opp flere medisinske bilder og sammenligne disse. Brukeren kan også laste opp en video og velge mellom forskjellige videobilder. Resultatene visualiseres ved hjelp av grønne nøkkelpunkter, matchende linjer, segmenteringsmasker og rektangler rundt interessante områder.

## Metode
- SIFT (Scale-Invariant Feature Transform): Identifiserer karakteristiske nøkkelpunkter og beregner tilhørende deskriptorer.
- BFMatcher: Sammenligner deskriptorer mellom to bilder.
- Lowe's ratio test: Filtrerer bort mindre pålitelige matcher ved bruk av en terskelverdi på 0,75.
- Gaussian Blur: Reduserer støy før segmentering.
- Otsu thresholding: Segmenterer bildet automatisk basert på pikselintensitet.
- Konturer: Identifiserer og markerer potensielle interesseområder (ROI).
- Differential frames: Beregner forskjellen mellom videobilder ved hjelp av cv2.absdiff().

Differensialbildene brukes til å fremheve områder med bevegelse og redusere påvirkning fra den stillestående bakgrunnen.

## Resultater
Applikasjonen ble testet med medisinske DICOM-bilder fra faglærer. Bildene 0051.dcm, 0052.dcm og 0054.dcm ga henholdsvis 732, 569 og 604 detekterte nøkkelpunkter. Ved sammenligning av 0051.dcm og 0052.dcm ble det funnet 69 matcher.

Videodelen ble testet med testvideoen vtest.avi fra OpenCV. Ved frame 148 ble det oppnådd følgende resultater:

| Metode | Detected features | Good matches |
|---|---:|---:|
| Video | 1648 | 1282 |
| Differential frames | 207 | 42 |

Differensialbildet hadde omtrent 87,4 % færre nøkkelpunkter enn det ordinære videobildet. Resultatene viser at mye av den stillestående bakgrunnen ble fjernet, samtidig som mennesker i bevegelse ble fremhevet. Segmenteringen og ROI-markeringen gjorde bevegelsesområdene tydligere.

## Begrensninger
Ved mange matchende nøkkelpunkter kan visualiseringen bli uoversiktlig, og enkelte nøkkelpunkter kan bli feilmatchet. Otsu-segmentering baserer seg på pikselintensitet og identifiserer derfor ikke nødvendigvis hele objekter eller anatomiske strukturer. Differensialbilder fungerer best når kameraet står stille.

## Konklusjon
Applikasjonen kombinerer feature extraction, feature matching, segmentering og differensialbilder i et felles brukergrensesnitt. Resultatene demonstrerer at metodene fungerer på både medisinske bilder og video, og at differensialbilder kan brukes til å fremheve områder med bevegelse. Løsningen dekker de tekniske funksjonskravene i oppgaven.