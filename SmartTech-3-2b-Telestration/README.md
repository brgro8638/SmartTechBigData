## Telestration Studio - Streaming of video b)

## Om prosjektet
Telestration Studio er en Python-applikasjon for videoannotering og bevegelsessporing i sanntid. Applikasjonen bruker webkameraet og lar brukeren tegne direkte på videostrømmen. Ved hjelp av Lucas-Kanade Optical Flow oppdateres annotasjonenes posisjon når kameraet beveger seg.

## Funksjonalitet
- Videostrømming i sanntid
- Frihåndstegning, linjer, piler og tekst
- Valg av farge
- Angre og slette annotasjoner
- Aktivere og deaktivere tracking
- Lagre videobilde med annotasjoner
- Kompensasjon for kamerabevegelse

## Teknologi
- Python
- OpenCV - bildebehandling og tracking
- NumPy - behandling av koordinater og matriser
- PyQt6 - grafisk brukergrensesnitt

## Installasjon
Installer nødvendige biblioteker:
    pip install -r requirements.txt

Start applikasjonen:
    python Telestration.py

Applikasjonen krever tilgang til webkamera.

## Resultater og begrensninger
Applikasjonen ble testet ved å tegne rundt et stillestående objekt og bevege kameraet i forskjellige retninger. Annotasjonen beholdt posisjonen sin rundt objektet.

Løsningen kompenserer hovedsakelig for global kamerabevegelse. Individuell objektbevegelse, raske kamerabevegelser og dårlig belysning kan redusere nøyaktigheten.