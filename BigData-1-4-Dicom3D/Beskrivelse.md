## Hva skulle gjøres?
Oppgaven gikk ut på å utvikle en applikasjon for clustering, segmentering og 3D-visualisering av medisinske bilder. Applikasjonen skulle støtte clustering-algoritmene KMeans, DBSCAN, WARD og BIRCH, automatisk generering av 3D-modeller og visualisering av differansebilder.

## Hva ble gjort?
Det ble utviklet en applikasjon i Python med PyQt6 som brukergrensesnitt. SimpleITK ble benyttet til innlasting og behandling av medisinske DICOM-bilder, scikit-learn til clustering og PyVista til 3D-visualisering.

Applikasjonen gir brukeren mulighet til å laste inn DICOM-serier, velge clustering-algoritme og ønsket antall clusters. Segmenteringen visualiseres som en 3D-modell som brukeren kan rotere og zoome.

Brukeren kan også vise segmenteringen sammen med originalbildet, justere intensitetsgrensene og sammenligne to medisinske bildesett ved hjelp av differansebilder.

## Metode
- KMeans: Grupperer voxler basert på avstanden til sentrene i et forhåndsbestemt antall clusters.
- DBSCAN: Grupperer voxler basert på tetthet og kan identifisere støy.
- WARD: Hierarkisk clustering som gradvis slår sammen grupper ved å minimere økningen i varians.
- BIRCH: Benytter en hierarkisk datastruktur for effektiv clustering av større datamengder.
- K-Nearest Neighbors (KNN): Benyttes til å tilordne clusteretiketter til resterende voxler ved bruk av WARD og DBSCAN.
- Segmentering: Genererer masker basert på resultatene fra clustering.
- 3D-visualisering: Visualiserer originalvolumet og segmenterte områder ved hjelp av PyVista.
- Differansebilder: Beregner intensitetsforskjellen mellom to medisinske bildesett etter resampling.

Bildedataene reduseres i størrelse før clustering for å redusere beregningstiden. Etter clustering tilpasses resultatene til originalvolumets størrelse.

## Resultater
Applikasjonen gjør det mulig å undersøke hvordan forskjellige clustering-algoritmer grupperer voxler basert på intensitetsverdier.

Segmenterte områder kan visualiseres individuelt eller sammen med originalbildet. Brukeren kan også undersøke antall voxler og prosentvis fordeling i de forskjellige clusterne.

Intensitetsgrensene må i enkelte tilfeller justeres manuelt for å oppnå en tydelig 3D-visualisering. Dette skyldes at forskjellige medisinske bildesett kan ha ulike intensitetsområder.

## Begrensninger
Clustering er basert på intensitetsverdier, og algoritmene identifiserer derfor ikke automatisk anatomiske strukturer.

Reduksjonen av bildedata før clustering kan føre til tap av mindre detaljer. Differansebilder forutsetter også at bildesettene er tilstrekkelig anatomisk justert.

En mulig forbedring ville vært å inkludere voxelens romlige posisjon i tillegg til intensitetsverdien ved clustering. Automatisk tilpasning av intensitetsgrensene kunne også forbedret brukeropplevelsen.

## Konklusjon
Applikasjonen kombinerer clustering, segmentering og 3D-visualisering av medisinske bilder i et felles brukergrensesnitt.

Løsningen demonstrerer hvordan forskjellige clustering-algoritmer kan benyttes til å gruppere og visualisere medisinske bildedata, samt hvordan differansebilder kan benyttes til å undersøke forskjeller mellom bildesett.