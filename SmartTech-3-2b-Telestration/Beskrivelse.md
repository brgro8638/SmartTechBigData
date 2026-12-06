## Hva skulle gjøres?
Oppgaven gikk ut på å utvikle en applikasjon hvor brukeren kan tegne og legge til annotasjoner direkte på en videostrøm. Annotasjonene skal følge motivet når kameraet beveger seg. Applikasjonen skulle også inneholde forskjellige tegneverktøy og benytte en tracking-algoritme som er gjennomgått i forelesningene.

## Hva ble gjort?
Det ble utviklet en applikasjon i Python med et grafisk brukergrensesnitt i PyQt6. OpenCV ble brukt til å hente video fra webkameraet, behandle videobildene og utføre bevegelsessporing.

Applikasjonen inneholder forskjellige annotasjonsverktøy, fargevalg og mulighet for å angre, slette og lagre annotasjoner sammen med videobildet. Tracking kan aktiveres og deaktiveres av brukeren.

## Metode
- Shi-Tomasi: Identifiserer karakteristiske punkter i videobildet.
- Lucas-Kanade Optical Flow: Beregner bevegelsen til punktene mellom to påfølgende videobilder.
- Affin transformasjon: Beregner translasjon, rotasjon og skalering basert på punktenes bevegelse.
- RANSAC: Reduserer påvirkningen fra feilaktig sporede punkter.
- NumPy: Behandler koordinater og transformasjonsmatriser.

Transformasjonsmatrisen brukes til å oppdatere annotasjonenes koordinater slik at de følger motivet ved kamerabevegelse.

## Resultater
Applikasjonen ble testet ved å tegne en sirkel rundt et stillestående objekt. Kameraet ble deretter beveget mot høyre, venstre, opp og ned. Sirkelen beholdt posisjonen sin rundt objektet, noe som demonstrerer at kompensasjon for kamerabevegelse fungerer.

## Begrensninger
Løsningen beregner global kamerabevegelse og sporer derfor ikke nødvendigvis objekter som beveger seg uavhengig av bakgrunnen. Raske kamerabevegelser og dårlig belysning kan også påvirke resultatet.

## Konklusjon
Applikasjonen kombinerer telestration, videobehandling og Lucas-Kanade Optical Flow i sanntid. Resultatene viser at løsningen fungerer ved moderate kamerabevegelser og dekker funksjonskravene i oppgaven.