## Hva skulle gjøres?
Oppgaven gikk ut på å utvikle en applikasjon som demonstrerer tapsbasert bildekomprimering ved hjelp av DCT og kvantisering. Det skulle lages tre forskjellige scenarioer hvor ulike frekvensområder fjernes fra bildet. Resultatene skulle visualiseres, sammenlignes og evalueres ved hjelp av PSNR.

## Hva ble gjort?
Det ble utviklet en webapplikasjon i Python ved hjelp av Streamlit. Brukeren kan laste opp et bilde som konverteres til gråtoner, skaleres til 256 x 256 piksler og deles inn i blokker på 8 x 8 piksler.

DCT brukes til å omgjøre pikselverdiene til frekvenskoeffisienter. Deretter benyttes kvantisering og tre egendefinerte frekvensmasker for å fjerne ulike frekvensområder:
Scenario A: Fjerner høye frekvenser
Scenario B: Fjerner lave frekvenser
Scenario C: Fjerner høye og lave frekvenser, og beholder mellomfrekvensene

Invers DCT brukes deretter til å rekonstruere bildene. Applikasjonen viser originalbildet, de tre rekonstruerte bildene og tilhørende PSNR-verdi.

Applikasjonen ble testet med medisinske bilder for å undersøke hvordan fjerning av ulike frekvenser påvirker bildets struktur, detaljer og kvalitet.

## Konklusjon
Løsningen demonstrerer betydningen av ulike frekvenser ved tapsbasert bildekomprimering. Lave frekvenser er viktige for å bevare bildets hovedstruktur, mens høye frekvenser bidrar til fine detaljer og skarpe overganger.

Ved hjelp av visuelle resultater og PSNR kan man sammenligne de tre scenarioene og undersøke hvor mye informasjon som går tapt.
