## Hva skulle gjøres?
Oppgaven gikk ut på å benytte generativ AI for å forbedre ulike aspekter ved medisinsk bildebehandling og 3D-rekonstruksjon. Oppgaven ga mulighet til å velge mellom forskjellige bruksområder, blant annet forbedring av segmentering, interpolering av manglende data, generering av 3D-strukturer og forbedring av bildeoppløsning.

Det ble valgt å fokusere på Super-Resolution for å undersøke hvordan generativ AI kan benyttes til å øke oppløsningen og forbedre den visuelle kvaliteten på medisinske bilder.

## Hva ble gjort?
Det ble utviklet en webapplikasjon i Python med Streamlit som brukergrensesnitt. Pillow ble brukt til bildebehandling, mens den ferdigtrente AI-modellen Real-ESRGAN ble benyttet til oppskalering av bildene.

Applikasjonen gir brukeren mulighet til å laste opp medisinske bilder i PNG-, JPG- og JPEG-format og gjennomføre AI-basert oppskalering.

Resultatene visualiseres ved å vise originalbildet og det AI-forbedrede bildet ved siden av hverandre. Applikasjonen viser også oppløsningen før og etter behandling og gir brukeren mulighet til å laste ned det forbedrede bildet.

## Metode
- RGB-konvertering: Konverterer bildet til RGB-format før videre behandling.
- Super-Resolution: Øker bildeoppløsningen ved å rekonstruere pikselverdier og bildedetaljer.
- GAN (Generative Adversarial Network): Består av en generator og en diskriminator som benyttes under treningen av modellen.
- Real-ESRGAN: Ferdigtrent GAN-basert modell som benyttes til oppskalering og bildeforbedring.
- Subprocess: Benyttes til å kjøre Real-ESRGAN fra Python-applikasjonen.
- Midlertidige filer: Benyttes til å lagre input- og outputbilder under AI-behandlingen.

Under treningen av en GAN forsøker generatoren å produsere realistiske bilder, mens diskriminatoren forsøker å skille genererte bilder fra ekte bilder. Gjennom denne prosessen lærer generatoren å produsere mer realistiske resultater.

I denne applikasjonen benyttes den ferdigtrente generatoren fra modellen realesrgan-x4plus. Det er derfor ikke nødvendig å trene modellen på nytt.

Modellen øker bildets bredde og høyde med en faktor på fire, noe som resulterer i 16 ganger så mange piksler.

I motsetning til tradisjonell interpolering, som beregner nye pikselverdier basert på eksisterende piksler, benytter Real-ESRGAN mønstre og strukturer som modellen har lært under treningen.

## Resultater
Applikasjonen ble testet med tre forskjellige typer medisinske bilder: MR av hjernen, CT av lungene og røntgen av ryggraden.
| Bilde | Original oppløsning | AI-forbedret oppløsning |
| --- | ---: | ---: |
| MR av hjernen | 795 x 787 | 3180 x 3148 |
| CT av lungene | 1536 x 1024 | 6144 x 4096 |
| Røntgen av ryggraden | 630 x 630 | 2520 x 2520 |

Resultatene viser at oppløsningen øker med en faktor på fire i både bredde og høyde på alle tre bildene.

På MR-bildet av hjernen fremstår bildet glattere, med mindre synlig bildestøy og tydeligere konturer enkelte steder.

På CT-bildet av lungene reduseres den synlige bildestøyen betydelig, men enkelte fine strukturer i lungene blir mindre tydelige.

På røntgenbildet av ryggraden fremstår enkelte konturer tydeligere, samtidig som noen fine detaljer ser ut til å bli glattet ut.

MR-bildet ga etter visuell vurdering den beste balansen mellom støyreduksjon og bevaring av detaljer.

Resultatene viser at høyere oppløsning ikke nødvendigvis betyr bedre medisinsk bildekvalitet.

## Begrensninger
Real-ESRGAN er utviklet for generell bildeforbedring og er ikke spesifikt trent på medisinske bilder.

Modellen kan derfor generere kunstige detaljer eller fjerne eksisterende anatomiske detaljer. Dette kan være problematisk innen medisinsk bildebehandling, hvor selv små detaljer kan være viktige.

Applikasjonen støtter ikke DICOM-format direkte. DICOM-bilder må derfor konverteres til et støttet bildeformat før behandling.

Resultatene er vurdert visuelt, og det er ikke benyttet objektive kvalitetsmål som PSNR eller SSIM mot et kjent referansebilde.

En mulig forbedring ville vært å benytte en modell som er spesifikt trent på medisinske bilder og sammenligne resultatene med tradisjonelle oppskaleringsmetoder.

## Konklusjon
Applikasjonen kombinerer generativ AI og Super-Resolution i et felles brukergrensesnitt for forbedring av oppløsning på medisinske bilder.

Resultatene demonstrerer hvordan Real-ESRGAN kan øke bildeoppløsningen, redusere synlig bildestøy og gjøre enkelte konturer tydeligere.

Løsningen fungerer på forskjellige typer medisinske bilder, men resultatene varierer avhengig av bildetype og bildets innhold.

Generativ AI har potensial innen medisinsk bildebehandling, men resultatene må kvalitetssikres for å sikre at viktig anatomisk informasjon ikke endres eller går tapt.