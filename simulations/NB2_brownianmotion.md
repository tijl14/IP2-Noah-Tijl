# NB 2: Brownian motion

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
```

```{warning}
Vergeet niet naar main te gaan, te pullen, een nieuwe branch te maken vanaf main en daarin verder te werken!
```


## Recap en uitbreiding

Je hebt al gezien hoe je een botsend deeltjesmodel maakt. Je startte toen met 1 of 2 deeltjes en kan dit uitbreiden naar ~100 deeltjes. Daarbij is het logisch om gebruik te maken van classes.

Voor het maken van een simulatie van gasmoleculen in een gesloten volume zal je logischerwijs de volgende stappen doorlopen:
1. bepalen van initiële condities
2. definiëren van de deeltjes
3. definiëren van volume met randvoorwaarden
4. simulaties bestaande uit:
    - bepaling van positie van deeltjes
    - controleren op onderlinge botsingen 
    - controleren op botsingen met wanden
    - aanpassen van eigenschappen zoals totaal volume of temperatuur
    - opslaan van gegevens
    
```{note}
Alhoewel het interessant is om steeds een animatie te maken van de beweging van de deeltjes, vraagt dit veel rekentijd. Je kan ook regelmatig een plot maken om te controleren of het programma werkt zoals je verwacht.
```


### De initiële condities

In onze simulatie gaan we uit van een aantal aannames. Bij deze aannames wil je dat de simulatie een voorspellende waarde heeft voor een reëel systeem, maar ook dat de benodigde rekenkracht voor het uitvoeren van de simulatie op te brengen is. We kiezen daarom voor de volgende condities:

- Onze model heeft een beperkt en constant aantal deeltjes.
- We maken gebruik van een 2D simulatie.
- De deeltjes voelen geen onderlinge kracht en ondergaan alleen elastische botsingen.
- (tijdens simuleren) De tijdstap is voldoende klein. (d.w.z. de afgelegde weg $v_0*dt$ is klein in vergelijking met de diameter van de deeltjes, zodat we geen botsingen missen)

Hieronder geven we een aantal constanten voor onze code. Om de simulatie straks te kunnen interpreteren, vergelijken we deze eerst met een realistische situatie:

```{exercise} Lucht in een fietsband
:label: ex-recap-1

Als model gaan we uit van een deel van het volume van een fietsband die onder een druk van 10 bar staat. Laat zien dat het gemiddelde volume $V_{molecuul}$ ongeveer overeenkomt met een kubus met ribben van $1.6 \; \mathrm{nm}$ is. Het antwoord gebruik je zo direct in de code hieronder. 
```

```{solution} ex-recap-1
p = 10 * 1e5
k_b = scipy.constants.Boltzmann             #(J/(molxkg), gasconstante bij kamertemp)
N = 1                                       #aantal moleculen
T = 293                                     #graden K, kamertemp

V = (N*k_b*T)/p          #formule voor het volume, uitkomt in m**3

print ('Het volume van een molecuul is: ', V, 'm³')
print ('Dus de lengte van 1 ribbe is ', V**(1/3), 'm, dat is ongeveer ', f"{V**(1/3)*1e9:.2g}", 'nm')
```

De simulatie die we gaan maken bevat maar twee dimensies. We kunnen het oppervlak per deeltje in deze simulatie daarom kiezen als het zojuist berekende $V_\text{molecuul}^{2/3}$.

Voor de gemiddelde snelheid, $v$, van een molecuul geldt dat

$$
    \frac{1}{2}m\left< v^2\right> = \frac{f}{2} k_B T.
$$

Hierbij is $m$ de massa van het deeltje, $f$ het aantal dimensies, $k_B$ de constante van Boltzmann en $T$ de temperatuur.

```{exercise} Snelheid van een gasmolecuul
:label: ex-recap-2
Laat zien dat de snelheid van een gasmolecuul bij kamertemperatuur in twee dimensies ongeveer $4\cdot 10^2 \, \mathrm{m/s}$ is.
Ook deze heb je hierna nodig.
```

```{solution} ex-recap-2
k_b = scipy.constants.Boltzmann             #(J/(molxkg), gasconstante bij kamertemp)
T = 293                                     #graden K, kamertemp
f = 2                                       #aantal dimensies
N_a = 6.02 * 1e23                           #Getal v avogrado
m = (28.97*1e-3)/N_a                         #gemiddelde massa van 1 molecuul

v = ((f*k_b*T)/m)**(1/2)                    #formule voor de snelheid, uitkomt in m/s

print ('De snelheid van een molecuul is: ', v, 'm/s')
print ('Dus afgerond:', f"{v:.1g}", 'm/s')
```

```{exercise} Radius
:label: ex-recap-3
In de python cell hieronder staan enkele waarden gegeven. Het aantal deeltjes $N=40$ is beperkt, dit om de rekentijd van het model te beperken. 
```

```{exercise} DT
:label: ex-recap-4
Bekijk de waarde van `DT`. Hoe zorgt deze waaarde ervoor dat het onwaarschijnlijk is dat een botsing gemist wordt? Zet in het groene commentaar bij elke constante in welk eenheid deze wordt weergegeven.
```

```{solution} ex-recap-4
Met een snelheid van 1 m/s en een radius van 0.3 (dus een doorsnede van 0.6m) zal je een Dt van 0.01 krijgen. Deze DT is meer dan klein genoeg om geen botsingen te missen, om een botsing te missen moeten 2 deeltjes elkaar volledig overslaan namelijk. Daarvoor hebben zij een snelheid nodig die per tijdstap meer dan één Radius aflegd. De gebruikte formule zorgt ervoor dat 0.1 * 'de tijd nodig om 1 radius te verplaatsen met de beginsnelheid', om een botsing te missen moet dus 10x zo hard worden gegaan t.o.v. de beginsnelheid, en het is onwaarschijnlijk dat dat gaat gebeuren.
```

Onze simulatie modelleert dus een klein systeem zonder rekening te houden met de kracht tussen de luchtmoleculen. Je zult zien dat we toch al behoorlijk wat van de processor vragen om deze berekeningen te doen. Om een meer realistische modelsimulatie te maken is daarom een serieuze uitdaging, die veel wiskunde en programmeerervaring vraagt. Op dit ogenblik wordt dit bijvoorbeeld gevraagd bij een van de eerste opdrachten van het vak 'Computational Physics' van de master Applied Physics. 

```python tags=["NB2_init"] editable=true slideshow={"slide_type": ""}
BOX_SIZE_0 = 10                # Hoogte en lengte startvolume
N = 40                         # Aantal deeltjes
V_0 = 1                        # Startsnelheid van deeltjes
RADIUS = 0.3                   # Straal van moleculen
DT = 0.1 * RADIUS / V_0        # Tijdstap om geen botsing te missen, DT in s
```

### Particle class
Ons `ParticleClass` definieert van een deeltje de massa $m$, snelheid $v$, positie $r$, en straal $R$. De positie moet per tijdstap bepaald worden. 

Nieuw aan `ParticleClass` zijn twee properties, nl. `momentum` en `kin_energy`. Een property is eigenlijk een variabele die samenhangt met de waarde van andere variabelen binnen de klasse. Om de interne consistentie te bewaren moet je de juiste waarde van deze variabele dus telkens afleiden en dat doe je met een functie. Zo geeft `kin_energy` de kinetische energie terug van het deeltje door die af te leiden van de variabelen `m` en `v`.

Buiten `ParticleClass` voegen we twee functies toe, die je ook al hebt gezien. De eerste heet `collide_detection` en detecteert of twee deeltjes onderling overlappen en dus botsen. De tweede heet `particle_collision` en berekent de nieuwe snelheden van de twee deeltjes ten gevolge van hun botsing.

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
# Maken van de class
class ParticleClass:
    def __init__(self, m, v, r, R):
        """ maakt een deeltje (constructor) """
        self.m = m                         
        self.v = np.array(v, dtype=float)  
        self.r = np.array(r, dtype=float)  
        self.R = R

    def update_position(self):
        """ verandert positie voor één tijdstap """
        self.r += self.v * DT 
            
    @property
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
    
def collide_detection(p1: ParticleClass, p2: ParticleClass) -> bool:
    """ Geeft TRUE als de deeltjes overlappen """
    dx = p1.r[0]-p2.r[0]
    dy = p1.r[1]-p2.r[1]
    rr = p1.R + p2.R
    return  dx**2+dy**2 < rr**2 
    #Note: np.linalg.norm(p1.r - p2.r) < (p1.R + p2.R) had ook gekund, maar is veel langzamer. Controleer zelf!

def particle_collision(p1: ParticleClass, p2: ParticleClass):
    """ past snelheden aan uitgaande van overlap """
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)
    
    # Als deeltjes van elkaar weg bewegen dan geen botsing
    if dot_product >= 0: # '='-teken voorkomt ook problemen als delta_r == \vec{0}
        return
        
    distance_squared = np.dot(delta_r, delta_r) 
    # Botsing oplossen volgens elastische botsing in 2D
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r
```

### Volume en randvoorwaarden

Voor het volume maken we gebruik van het oppervlak van een `pyplot`, net zoals we dat in de vorige werkbladen gedaan hebben. Daar is op dit ogenblik niets anders voor nodig dan een functie die de deeltjes laat botsen met de wanden.

Je hebt hiervoor al een voorbeeld van gezien, maar hieronder gebruiken we een andere vorm. Als je code ontwikkelt is het zaak om regelmatig en structureel te controleren of je code klopt. Het maakt daarbij niet uit of de code door jezelf is gemaakt, door een ander (zoals de docent) is aangeboden of van een generatieve AI komt. Hoe langer je code toevoegt zonder een controle uit te voeren hoe groter de kans is dat je fout op fout stapelt en niet meer kan traceren wat er precies mis is. 

We maken gebruik van een truc die in veel simulaties wordt gebruikt: we maken gebruik van periodieke randvoorwaarden. In dit geval wil dit zeggen dat een deeltje dat botst met de wand aan de ene kant van het volume, aan de andere kant verschijnt met exact dezelfde snelheid. Op deze manier verandert de snelheid van een deeltje niet bij het botsen met de wand en blijven alle behoudswetten gelden. Die behoudswetten kunnen we straks goed controleren.

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def box_collision(particle: ParticleClass):
    ''' botsing met wanden geeft periodieke randvoorwaarden '''
    for i in range(2):
        if particle.r[i] > BOX_SIZE_0 / 2:
            particle.r[i] -= BOX_SIZE_0 
        elif particle.r[i] < -BOX_SIZE_0 / 2:
            particle.r[i] += BOX_SIZE_0
```

### Maken van de simulatie

Nu dat we alle benodigde functies hebben, kunnen we ze in de juiste structuur zetten om de simulatie uit te voeren.


#### Bepaling positie deeltjes

Eerst moeten we alle deeltjes aanmaken en de startwaardes van hun variabelen invoeren:


```{exercise}
:label: ex-recap-5
Leg uit dat d.m.v. onderstaande code de deeltjes allemaal dezelfde snelheid hebben en uniform verdeeld zijn over de box.
```

```{solution} ex-recap-5
Doordat de 'pos' variabele wordt bepaald met de formule np.random.uniform worden de deeltjes uniform verdeelt, de eigenschappen in de formule zorgen ervoor dat de deeltjes binnen de box liggen, namelijk binnen -5.3 en 5.3. \
De snelheid wordt bepaald en berekend aan de hand van $v_{0}$ (de originele snelheid). Door eerst een random getal te kiezen voor $v_{x}$ dat tussen $\pm v_{0}$ ligt. Vervolgens is de volgende formule: \
$v_{tot} = v_{0} = \sqrt{v_{x}^2 + v_{y}^2} $ \
Omgeschreven naar: \
$v_{y} = \sqrt{v_{0}^2 - v_{x}^2} $\
Om aan de hand van de restwaarde $v_{y}$ te bepalen. Door gebruik van de formule voor de lengte van een vector is dus elke vector (en vanwege het feit dat alle deeltjes dezelfde intervallen gebruiken) de snelheid van elk deeltje hetzelfde.
```

```python tags=["NB2_init"] editable=true slideshow={"slide_type": ""}
def create_particles(particles):
    ''' Leegmaken en opnieuw aanmaken van deeltjes '''
    particles.clear
    for i in range(N):
        vx = np.random.uniform(-V_0, V_0)
        vy = np.random.choice([-1, 1]) * np.sqrt(V_0**2 - vx**2)        
        pos = np.random.uniform(-BOX_SIZE_0/2 + RADIUS, BOX_SIZE_0/2 - RADIUS, 2)
        particles.append(ParticleClass(m=1.0, v=[vx, vy], r=pos, R=RADIUS))
```

#### Controleren op onderlinge botsingen

Om de botsingen van alle deeltjes goed te verwerken moeten we controleren welke paren deeltjes met elkaar moeten botsen en deze botsingen één keer uitvoeren. 


```{exercise}
:label: ex-recap-6
Leg uit hoe er in onderstaande code wordt voorkomen dat de botsing tussen twee deeltjes dubbel wordt uitgevoerd.
```

```{solution} ex-recap-6
Deze code checkt eerst of de 2 particles gebotst zijn (met collide_detection), en als dat zo is dan zorgt het ervoor dat particle collision plaatsvindt. Het zorgt ervoor dat een botsing niet dubbel wordt uitgevoerd door te zorgen dat voor elk deeltje alleen de deeltjes waarmee het nog niet gecheckt is te checken. Dus als er 6 deeltjes zijn worden er in totaal 5! checks uitgevoerd, deeltje 0 eerst 5 keer, deeltje 1 daarna 4 keer, enz.
```

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def handle_collisions(particles):
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    global aantal_botsingen
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i+1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                aantal_botsingen += 1
```

#### Controleren op botsingen met wanden

Voor het bepalen of deeltjes botsen met de wanden maken we gebruik van de functie die we net hebben aangepast.

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def handle_walls(particles):
    ''' botsing met wanden controleren voor alle deeltjes in volume '''
    for p in particles:
        box_collision(p)
```

#### Integreren in tijdstap

Nu moeten we alle functies op de juiste manier combineren om de simulatie een tijdstap te laten maken:

```python editable=true slideshow={"slide_type": ""} tags=["NB2_init"]
def take_time_step(particles):
    for p in particles:
        p.update_position()
        
    handle_collisions(particles)
    handle_walls(particles)  

```

### Uitvoeren simulatie en tonen resultaat

Zoals aangegeven, kunnen we een animatie maken van de positie en snelheid als functie van de tijd, maar we kunnen ook het eindresultaat tonen en interpreteren:

```python
aantal_botsingen = 0

particles = []
create_particles(particles)
for i in range(100):
    take_time_step(particles)

plt.figure()
plt.xlabel('x')
plt.ylabel('y')
plt.gca().set_aspect('equal')
plt.xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
plt.ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)

for p in particles:
    plt.plot(p.r[0], p.r[1], 'k.', ms=25)
    plt.arrow(p.r[0], p.r[1], p.v[0], p.v[1], 
              head_width=0.05, head_length=0.1, color='red')
plt.show()
```

### Toevoegen animatie

Zoals gezegd: het kost veel meer rekenkracht om een animatie te maken over de tijd. Soms kan het wel helpen om te zien of de simulatie aan alle verwachtingen voldoet. 

```python

```

```python
fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_aspect('equal')
dot, = ax.plot([], [], 'ro', ms=13);

def init():
    dot.set_data([], [])
    return dot,

def update(frame):
    take_time_step(particles)
    dot.set_data([p.r[0] for p in particles], [p.r[1] for p in particles])
    return dot,

ani = FuncAnimation(fig, update, frames=100, init_func=init, blit=True, interval=50)
HTML(ani.to_jshtml())
```

### Controle code

Om te controleren of onze code werkt passen we nu de code aan.

```{exercise}
:label: ex-recap-7
Voeg aan de simulatie een regel toe die voor elke tijdstap bepaalt wat de totale kinetische energie is voor alle deeltjes en neem deze waarde op in een array die bij elke tijdstap met één element groeit in lengte. Maak vervolgens een plot van de totale kinetische energie als functie van de tijd gedurende een simulatie van 100 tijdstappen.
```

```python tags=["NB2_ex7"]
# plotten van kinetische energie als functie van tijd

particles = []
energy_tot = []
create_particles(particles)
for i in range(100):
    take_time_step(particles)
    # voeg de som van de kinetische energie in deze stap toe aan energy_tot
    ### YOUR CODE HERE ###
    energy_tot.append(sum(p.kin_energy for p in particles))


# plot de figuur van de kinetische energie als functie van de tijd. 

t_array = np.arange(1,101) #let op! begint bij 1 en niet bij 0
plt.figure()
plt.plot (t_array, energy_tot)
plt.ylim (19.99999999999999,20.00000000000001)
plt.show

```

```{exercise} 
:label: ex-recap-8
Als je heel nauwkeurig naar de waarde voor de totale kinetische energie kijkt, dan varieert deze toch. Zoom hiervoor goed in op de as voor de energie. Op welke energieschaal gebeurt dit en is de oorzaak?
```

```{solution} ex-recap-8
Dit gebeurt op de energieschaal: (19.99999999999999,20.00000000000001; oftewel een orde van grootte van 10e-15), dat komt omdat python (en computers over het algemeen) niet goed kunnen afronden. Dat concept heet Floating-point error mitigation: het houdt in dat python hele getallen (integers) soms afrond als kommagetallen met veel nullen. Bijvoorbeeld 3 -> 3.00000000000000000003.
```


Voor simulaties waarbij de kans op botsingen heel groot is (richting vloeistof), is er een handige methode om de snelheid van je simulatie op te voeren.
In onderstaande code wordt daar een voorbeeld van gegeven.

```{code} python
def handle_collisions(particles):
    ignore_list = []
    for i, p1 in enumerate(particles):
        if p1 in ignore_list:
            continue
        for j, p2 in enumerate(particles):
            if p1 is p2:
                continue                
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                ignore_list.append(p2)
```

```{exercise} Controleren van beperkingen 🌶 
:label: ex-recap-10

Leg uit wat deze code precies doet. 

Maak een script waarbij twee deeltjes met dezelfde (absolute) snelheid op een derde deeltje afbewegen en tegelijk zouden botsen.
- Laat zien dat 'slechts' twee deeltjes een interactie met elkaar aan gaan.
- Leg uit waarom dat een acceptabele benadering is wanneer je veel deeltjes botsingen per tijdseenheid hebt.
- Voor wie een uitdaging wil: maak een grafiek met het aantal botsingen per tijdseenheid. Dit om bovenstaande benadering verder te verantwoorden.
```


### ex. 9 - Botsing diagonaal

```python
##exercise 9
P1 = ParticleClass (m=1.0, v = [1.0, 1.0], r = [-2.2,-2], R = 0.3)
P2 = ParticleClass (m=1.0, v = [-1.0, 1.0], r = [2.2,-2], R = 0.3)
P3 = ParticleClass (m=1.0, v= [0,0], r = [0,0], R = 0.3)
#RADIUS = 0.3
particles = [P1, P2, P3]
print (particles)
```

```python
fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_aspect('equal')
dot, = ax.plot([], [], 'ro', ms=13);

def init():
    dot.set_data([], [])
    return dot,

def update(frame):
    take_time_step(particles)
    dot.set_data([p.r[0] for p in particles], [p.r[1] for p in particles])
    return dot,

ani = FuncAnimation(fig, update, frames=100, init_func=init, blit=True, interval=50)
HTML(ani.to_jshtml())

```

### ex. 9 - Horizontale botsing

```python
##exercise 9 - Deeltjes Horizontaal.
P4 = ParticleClass (m=1.0, v = [1.0, 0], r = [-2,0], R = 0.3)
P5 = ParticleClass (m=1.0, v = [-1.0, 0], r = [2,0], R = 0.3)
P6 = ParticleClass (m=1.0, v= [0,0], r = [0,0], R = 0.3)
#RADIUS = 0.3
particles2 = [P4, P5, P6]
print (particles2)
```

```python
fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_aspect('equal')
dot, = ax.plot([], [], 'ro', ms=13);

def init():
    dot.set_data([], [])
    return dot,

def update(frame):
    take_time_step(particles2)
    dot.set_data([p.r[0] for p in particles2], [p.r[1] for p in particles2])
    return dot,

ani = FuncAnimation(fig, update, frames=100, init_func=init, blit=True, interval=50)
HTML(ani.to_jshtml())

```

```python
print ('Bij mij werkt het nog raarder, als ik 2 deeltjes laat botsen werkt het wel,',
        'maar bij botsingen met 3 deeltjes botsen ze niet eens echt, maar blijft er een afstand tussen voordat de deeltjes elkaar raken, terwijl wel de botsingsfunctie runt.')

print ('Edit:')
print ('NVM, ik had de R van mijn 3e partical verkeerd ingesteld (1.0, ipv 0.3) waardoor het ghost botsingen leken te zijn, wat niet echt zij was maar eerder een visuele glitch.',
      'Nu is dit probeelm opgelost.')

print ('Wat mij vooral opvalt is dat botsing niet gelijkwaardig is zoals het hoort te zijn (waarschijnlijk door de volgorde van de updates van de code) en dat het er inderdaad',
       'op lijkt dat slechts 2 deeltjes daadwerkelijk botsen, dat is schappelijk aangezien er zoveel botsingen zijn dat dit geen belangrijke gevolgen zal hebben voor de simulatie.')
```

### punt 3 van ex.9 (opnieuw gekopiëerde code voor toegankelijkheid)

```python
## 2 aanpassingen gedaan op aantal botsingen: (Bij functie - handle_collisions)
# 'global aantal_botsingen' & 'aantal_botsingen += 1'
botsingen_array = np.array([]) ##aanpassing
aantal_botsingen = 0 ##aanpassing

fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_ylim(-BOX_SIZE_0/2, BOX_SIZE_0/2)
ax.set_aspect('equal')
dot, = ax.plot([], [], 'ro', ms=13);

def init():
    dot.set_data([], [])
    return dot,

def update(frame):
    global aantal_botsingen  ##aanpassing
    global botsingen_array   ##aanpassing
    take_time_step(particles)
    dot.set_data([p.r[0] for p in particles], [p.r[1] for p in particles])
    botsingen_array = np.append (botsingen_array, aantal_botsingen) ##aanpassing
    return dot,

ani = FuncAnimation(fig, update, frames=100, init_func=init, blit=True, interval=50)
HTML(ani.to_jshtml())
```

```python
#print (botsingen_array)
x_frames = np.linspace (1, len(botsingen_array), len(botsingen_array)) ##tijd maken

plt.figure ()
plt.plot (x_frames, botsingen_array, 'r-', label = 'aantal botsingen')
plt.ylabel ('aantal botsingen')
plt.xlabel ('$t$ in $s$')
plt.show ()

```

````{tip} Nog sneller
Er is een manier om je script nog sneller te maken. 
Die methode gaat wel voorbij aan wat we verwachten van eerstejaars, maar het idee is de moeite waard om te bekijken.
Bij $N$ deeltjes zou je $\frac{N(N-1)}{2}$ mogelijke botsingen moeten bekijken. 
Door gebruik te maken van een ignore list maak je die mogelijk aantal botsingen al een stuk minder.
Maar je zou ook er van uit kunnen gaan dat botsingen slechts plaats vinden met deeltjes die in de buurt zijn.
Als je een grid maakt en elk deeltje in een grid zet, hoeft elk deeltje slechts in de naastgelegen velden te "kijken" of daar een deeltje aanwezig is waarmee een botsing kan plaats vinden.

In onderstaande figuur is dat weergegeven. 
Het lichtrode deeltje heeft potentieel maar negen mogelijke botsingen. 
Dat script kan verder geoptimaliseerd worden door van links naar rechts per grid te lopen, dan hoeven zelfs niet alle velden bekeken te worden.

```{figure} ../figures/grid.png
:width: 50%
```

````


In de volgende notebooks maken we veelal gebruik van numpy functies.
In sommige gevallen is dat sneller, maar lang niet altijd.
Het is good-practice om na te gaan wat sneller is.
Aan de andere kant moet de tekst ook leesbaar blijven...

Als onderdeel om excellent te scoren verwachten we dat je een aantal checks tussendoor doet om code sneller te maken.
In onderstaande testcode, gemaakt door Josh Sleijfer wordt een van die functies getest.
Wat blijkt?
Voor "kleine" vectoren is het sneller om geen gebruik te maken van Numpy maar voor grotere vectoren wel!

```{code} python
import numpy as np
import time

L = 2                # lengte van de vector
repeats = 1_000_000  # aantal herhalingen

rnd_vec1 = np.random.rand(L, repeats)
 
# test numpy dot product
t0 = time.perf_counter()
for vec1 in rnd_vec1.T:
    dot = np.dot(vec1, vec1)
t1 = time.perf_counter()

print(f"Numpy: Time taken for {repeats} dot products of length {L}: {t1 - t0:.4f} seconds")

# test no numpy dot product 
t0 = time.perf_counter()
for vec1 in rnd_vec1.T:
    dot = vec1[0] * vec1[0] + vec1[1] * vec1[1] # + vec1[2] * vec1[2] + vec1[3] * vec1[3] # don't forget to adjust!
t1 = time.perf_counter()

print(f"No Numpy: Time taken for {repeats} dot products of length {L}: {t1 - t0:.4f} seconds")

# test fully vectorized 
t0 = time.perf_counter()
dot = np.sum(rnd_vec1[0] * rnd_vec1[0] + rnd_vec1[1] * rnd_vec1[1])
t1 = time.perf_counter()
print(f"Fully vectorized: Time taken for {repeats} dot products of length {L}: {t1 - t0:.4f} seconds")

```



## Brownian motion

Een van de bekendste voorbeelden van botsende deeltjes in de natuur is Brownian motion.
Fijn gemalen pollen in water lijken te dansen in willekeurige richting.
Dit komt doordat de pollen worden geraakt door watermoleculen die in alle richtingen bewegen.
Omdat de pollen veel zwaarder zijn dan watermoleculen, dus de beweging van de pollen is veel langzamer en minder "intens" dan die van de watermoleculen.
Dit proces van willekeurige beweging door botsingen met kleinere deeltjes wordt Brownian motion genoemd en kunnen we simuleren op basis van ons (premature) botsingsmodel.
Daarbij kunnen we ook gebruik maken van de zojuist geleerde manier van tracking van deeltjes, waarbij we een zowel het zware bolletjes als een enkel deeltje kunnen volgen.

Let op!
We bestuderen hier nog geen thermische effecten, deze opdrachten zijn met name bedoeld om beter te begrijpen hoe het botsingsmodel in elkaar zit.

Voor een theoretische achtergrond over Brownian motion, verwijzen we naar de [Feynman lectures on Physics](https://www.feynmanlectures.caltech.edu/I_41.html).

```{warning}
In dit notebook zitten delen waar ruimte is om code toe te voegen, maar waarbij je denkt... waarom dan?
In een latere opdracht moet je terug naar die cell en de juiste code toevoegen.
```

```python
import numpy as np
import matplotlib.pyplot as plt
```

```python tags=["NB2_init"]
# Maken van de ParticleClass

class ParticleClass:
    # Het maken van het deeltje
    def __init__(self, m, v, r, R, c):
        self.m = m                         
        self.v = np.array(v, dtype=float)  
        self.r = np.array(r, dtype=float)  
        self.R = R  
        self.c = c

    # Het updaten van de positie, eventueel met zwaartekracht
    def update_position(self):
        self.r += self.v * dt #+ 1/2 * a * dt**2  
              
    # Harde wand
    def boxcollision(self):
        if abs(self.r[0]) + self.R > Box_length: 
            self.v[0] = -self.v[0]                                  # Omdraaien van de snelheid
            self.r[0] = np.sign(self.r[0]) * (Box_length - self.R)  # Zet terug net binnen box                 
        if abs(self.r[1]) + self.R > Box_length: 
            self.v[1] = -self.v[1]     
            self.r[1] = np.sign(self.r[1]) * (Box_length - self.R) 
            
    @property
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
```

```python tags=["NB2_init"]
# Aanmaken van de randvoorwaarden en initiele condities
Box_size_0 = 10
Box_length_0 = Box_size_0/2
Box_length = Box_length_0     # De grootte van de box kan wijzigen!

# Particles
dt = 0.1
particles = []
N = 40
v_0 = 1

dt = 0.04

# Aanmaken van deeltjes

particles.append(ParticleClass(m=0.05, v=[0, 0], r = Box_length_0*np.random.uniform(-1,1,2), R=.4,c='green')) #Licht deeltje, als particle [0]

for i in range(N-2): #Aantal x repeats 1 minder gemaakt om particle [0] een licht deeltje te maken.
    vx = np.random.uniform(-v_0,v_0)
    vy = np.random.choice([-1, 1])*np.sqrt(v_0**2-vx**2)        
    pos = Box_length_0*np.random.uniform(-1,1,2)
    particles.append(ParticleClass(m=1.0, v=[vx, vy], r = pos, R=.4,c='blue'))  #Let op! R van .5 naar .4 verandert omdat de deeltjes niet fysiek botsten, nu wel.

particles.append(ParticleClass(m=20.0, v=[0, 0], r = [0, 0], R=.5,c='red')) # voegt een laatste, veel zwaarder, deeltje toe. In het rood gemarkeerd.



```

```{exercise} Brownian motion
:label: ex-brownian-1

Leg uit wat er in de laatste regel van bovenstaande script gebeurt.
Voeg voor deze regel goede metadata toe.
```

```{solution} ex-brownian-1
In de laatste regel wordt een nieuw deeltje aangemaakt, wat veel zwaarder is dan andere deeltjes, en dat deeltje wordt toegevoegd aan de particles array. Dit is de pollen en wordt afgebeeld als rood bolletje tegenover alle blauwe bolletjes.
```


Er is een doos vol met deeltjes op willekeurige positie aangemaakt.
We willen kijken waar de deeltjes zijn terechtgekomen.
Hieronder staat dit weergegeven. 



```python
# Inspecteren van beginsituatie
plt.figure()

plt.xlabel('x')
plt.ylabel('y')

plt.xlim(-Box_length_0,Box_length_0)
plt.ylim(-Box_length_0,Box_length_0)


for particle, particle_object in enumerate(particles):
    plt.plot(particle_object.r[0],particle_object.r[1],color=particle_object.c,marker='.')
    plt.arrow(particle_object.r[0],particle_object.r[1], 
              particle_object.v[0],particle_object.v[1], 
              head_width=0.05, head_length=0.1, color='red')
plt.show()

```

```{exercise} 
:label: ex-brownian-2

Er staat ook code met comments ervoor, wat doet deze code? 
Check je antwoord door de comments weg te halen.
Hoe wordt er voor gezorgd dat de snelheid van elk deeltje gelijk is?
```

```{solution} ex-brownian-2
*Van tevoren:* \
Deze code voegt pijlen toe aan de deeltje om aan te geven hoe deze deeltjes gaan bewegen. Botsingen worden hierin niet meegenomen.  
*Achteraf:* \
Dit klopt

De snelheid is van alle deeltjes gelijk door hetzelfde concept als eerder in deze notebook gebruikt werdt. Eerst wordt een willekeurige x-snelheid bepaalt, tussen -v_0 en v_0. Dan de (absolute) restwaarde genomen van de x snelheid en de v_0, die dan een van twee y-richtingen meekrijgt (naar boven of naar beneden). Aangezien de lengte van de vector, en dus de snelheid, wordt bepaald door \
$v_{0} = v_{tot} = \sqrt{v_{x}^2 + v_{y}^2} $  hebben alle deeltjes daardoor dus dezelfde snelheid. Eigenlijk wordt $v_{x}$ dus random bepaald en vervolgens daarmee $v_{y}$ door de formule van eerder om te schijven naar $v_{0} = ...$
```

We gaan nu de functies van de simulatie weer aanroepen:

```python
# Het bepalen of er een botsing plaats vindt
def collide_detection(self, other):
    dx = self.r[0] - other.r[0]
    dy = self.r[1] - other.r[1]
    rr = self.R + other.R
    return  dx**2+dy**2 < rr**2 
        
def particle_collision(p1: ParticleClass, p2: ParticleClass):
    """ past snelheden aan uitgaande van overlap """
    m1, m2 = p1.m, p2.m
    delta_r = p1.r - p2.r
    delta_v = p1.v - p2.v
    dot_product = np.dot(delta_r, delta_v)
    
    # Als deeltjes van elkaar weg bewegen dan geen botsing
    if dot_product >= 0: # '='-teken voorkomt ook problemen als delta_r == \vec{0}
        return
    
    distance_squared = np.dot(delta_r, delta_r) 
    # Botsing oplossen volgens elastische botsing in 2D
    p1.v -= 2 * m2 / (m1 + m2) * dot_product / distance_squared * delta_r
    p2.v += 2 * m1 / (m1 + m2) * dot_product / distance_squared * delta_r

def handle_collisions(particles):
    global counter
    """ alle onderlinge botsingen afhandelen voor deeltjes in lijst """
    num_particles = len(particles)
    for i in range(num_particles):
        for j in range(i+1, num_particles):
            if collide_detection(particles[i], particles[j]):
                particle_collision(particles[i], particles[j])
                counter += 1

```

In onderstaande code geven we de code voor de simulatie en volgen we de positie van het zware deeltje. 

```python
# tracken van het zware deeltje
botsingen = []

track_x = []
track_y = []

track_x2 = []
track_y2 = []

for i in range(400):
    counter = 0 
    
    for p in particles:        
        p.update_position()    # Update positie        
        p.boxcollision()         # Wandbotsing werkt per deeltje
        
    handle_collisions(particles)

    botsingen.append (counter)
    
    track_x.append(particles[N-1].r[0])
    track_y.append(particles[N-1].r[1])
    track_x2.append(particles[0].r[0])
    track_y2.append(particles[0].r[1])
    

plt.figure()
plt.plot(track_x,track_y,'r')
plt.plot(track_x2,track_y2,'g')
plt.xlim (-Box_length_0, Box_length_0)
plt.ylim (-Box_length_0, Box_length_0)
plt.show()

print (botsingen)
```

```python editable=true slideshow={"slide_type": ""} tags=["remove-input", "remove-output"]
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
from matplotlib.animation import FFMpegWriter


# ---- tracking arrays ----
track_x, track_y = [], []          # zwaar deeltje (bijv. particles[N-1])
track_x2, track_y2 = [], []        # tweede deeltje (bijv. particles[0])
botsingen = []

# ---- figure setup ----
fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-Box_size_0/2, Box_size_0/2)
ax.set_ylim(-Box_size_0/2, Box_size_0/2)
ax.set_aspect('equal')

# alle deeltjes als rode punten
dots, = ax.plot([], [], 'ro', ms=18)

# de twee deeltjes extra benadrukken
heavy_dot, = ax.plot([], [], 'ko', ms=26)   # zwaar, let op! verandert van ms=20 naar =26 om te zorgen dat de deeltjes fysiek botsen.
light_dot, = ax.plot([], [], 'bo', ms=18)   # tweede (blauw)

# ---- NIEUW: lijnen voor de paden ----
heavy_path, = ax.plot([], [], 'k-', lw=1, alpha=0.8)
light_path, = ax.plot([], [], 'b-', lw=1, alpha=0.8)

def init():
    dots.set_data([], [])
    heavy_dot.set_data([], [])
    light_dot.set_data([], [])
    heavy_path.set_data([], [])
    light_path.set_data([], [])
    return dots, heavy_dot, light_dot, heavy_path, light_path

def update(frame):
    global counter
    counter = 0

    for p in particles:
        p.update_position()
        p.boxcollision()

    handle_collisions(particles)

    botsingen.append(counter)

    # ---- track punten ----
    track_x.append(particles[N-1].r[0])
    track_y.append(particles[N-1].r[1])

    track_x2.append(particles[0].r[0])
    track_y2.append(particles[0].r[1])

    # ---- update alle deeltjes ----
    xs = [p.r[0] for p in particles]
    ys = [p.r[1] for p in particles]
    dots.set_data(xs, ys)

    # ---- update de 2 highlights ----
    heavy_dot.set_data([track_x[-1]], [track_y[-1]])
    light_dot.set_data([track_x2[-1]], [track_y2[-1]])

    # ---- NIEUW: update de paden ----
    heavy_path.set_data(track_x, track_y)
    light_path.set_data(track_x2, track_y2)

    return dots, heavy_dot, light_dot, heavy_path, light_path

ani = FuncAnimation(fig, update, frames=400, init_func=init, blit=True, interval=50)
HTML(ani.to_jshtml())


# writer = FFMpegWriter(
#     fps=30,
#     metadata=dict(artist='Jij'),
#     bitrate=5000
# )

# ani.save("deeltjes_hd.mp4", writer=writer, dpi=200)
#ani.save("deeltjes.gif", writer="pillow", fps=20)
```

```{exercise} Brownian motion in beeld
:label: ex-brownian-3
- Draai de simulatie een keer en bestudeer de output.
- Voeg zelf een tweede tracking toe van een licht deeltje en verbeter de plot.
- Wat zijn overeenkomsten en verschillen tussen de beweging van de twee deeltjes?
- Wat valt je op als je de simulatie een aantal keer runt?
```

```{solution} ex-brownian-3
- Beide deeltjes bewegen vrij random, alleen het lichte deeltje beweegt (logischerwijs) veel meer, aangezien het lichte gewicht ervoor zorgt dat het minder kracht kost om dit lichte deeltje te bewegen. 
- Wat mij opvalt als ik de simulatie een aantal keer run is dat de beide deeltjes steeds totaal andere paden afleggen. Dit is niet logisch, aangezien elk deeltje met dezelfde startwaardes begint en met dezelfde regels (tenzij ik de cel 2, die de particles aanmaakt met random eigenschappen, opnieuw run). Fysisch gezien zou de weg natuurlijk elke keer hetzelfde moeten zijn.
```


We zouden gevoel willen krijgen voor het aantal botsingen dat per tijdseenheid plaatsvindt. 
Elke keer dat er een botsing plaatsvindt, zou de counter met 1 omhoog moeten gaan.
Idealiter wordt het aantal botsingen opgeslagen in een array zodat je het aantal botsingen als functie van de tijd kunt weergeven.

```{exercise}
Pas bovenstaand idee toe in de eerder gemaakte code.
Plot hieronder het aantal botsingen als functie van de tijd.
```

```python
### YOUR CODE HERE ###
#print (botsingen)
x = np.linspace (1, len(botsingen), len(botsingen))

plt.figure (figsize = (20, 4))
plt.plot (x, botsingen, 'r-', markersize = 0.01)
plt.xlim (min(x), max(x))
plt.show ()
```

```{warning} 🌶 Let op!
:icon: false
De onderstaande opdrachten vallen buiten de stof maar tellen mee als je excellent wilt behalen.
```

In zulke fysica modellen is de afgelegde weg (afstand tussen begin en eindpunt) van belang.
Deze afgelegde weg zegt iets over de snelheid van difussie.
Idealiter bekijken we een histogram.
Maar voor een histogram hebben we veel deeltjes nodig.



```{exercise} Afgelegde weg 🌶
:label: ex-brownian-4

- Maak een simulatie met 361 deeltjes, waarvan 1 zwaar deeltje.
- Houd rekening met de boxgrootte, deze moet mee schalen!
- Maak een histogram van de afgelegde weg voor alle deeltjes. 
- Geef de afgelegde weg van het grote deeltje duidelijk aan.
```



```{warning}  Let op!

Voor onderstaande 2 cellen niet de kernel restarten aub. Heb de 'def functies' niet opnieuw erbij gehaald
```

```python

# Aanmaken van de randvoorwaarden en initiele condities
Box_size_0 = 30               #9x zoveel deeltjes dus een 3x zo grote doos (want oppervlakt schaalt kwadratisch)
Box_length_0 = Box_size_0/2
Box_length = Box_length_0     # De grootte van de box kan wijzigen!

# Particles
dt = 0.1
particles = []
N = 361
v_0 = 1

dt = 0.04

# Aanmaken van deeltjes

for i in range(N-1): #Aantal x repeats 1 minder gemaakt om particle [0] een licht deeltje te maken.
    vx = np.random.uniform(-v_0,v_0)
    vy = np.random.choice([-1, 1])*np.sqrt(v_0**2-vx**2)        
    pos = Box_length_0*np.random.uniform(-1,1,2)
    particles.append(ParticleClass(m=1.0, v=[vx, vy], r = pos, R=.4,c='blue'))  #Let op! R van .5 naar .4 verandert omdat de deeltjes niet fysiek botsten, nu wel.

particles.append(ParticleClass(m=20.0, v=[0, 0], r = [0, 0], R=.5,c='red')) # voegt een laatste, veel zwaarder, deeltje toe. In het rood gemarkeerd.

```

```python
#beginposities vaststellen.

beginposities = []

for particle in particles:
    beginposities.append (particle.r)

beginposities = np.array(beginposities)

#Simulatie runnen, 400 is wat lang dus kan het ook korter
for i in range(400):  
    for p in particles:        
        p.update_position()    # Update positie        
        p.boxcollision()         # Wandbotsing werkt per deeltje
        
    handle_collisions(particles)

#eindposities vaststellen
eindposities = []

for particle in particles:
    eindposities.append (particle.r)

eindposities = np.array (eindposities)   

#Afgelegde afstand berekenen
def afgelegde_weg (particle):
    dx = eindposities [particle, 0] - beginposities [particle, 0]
    dy = eindposities [particle, 1] - beginposities [particle, 1]
    return np.sqrt (dx**2 + dy**2)
    
AW_array = [] #'afgelegde afstand array'

for particle in range(N):
    AW_array.append (float(afgelegde_weg (particle))) 


#plotten van het histogram
plt.figure ()
plt.ylabel ('aantal deeltjes')
plt.xlabel ('afgelegde afstand')

aantallen, bin_randen, balken = plt.hist(AW_array, bins=25)

#afgelegde afstand zware deeltje specifiek - even tussendoor
print ('De afgelegde afstand van het zware deeltje is:', AW_array [-1])
x_zwaar, y_zwaar = [AW_array [-1], AW_array [-1]], [0, max(aantallen)+10] #Arrays om een rechte lijn te maken, om aan te geven wat de afgelegde weg is van het zware deeltje.

plt.plot (x_zwaar, y_zwaar, 'k--', label = 'afgelegde afstand van het zware deeltje')

plt.xlim (0, max(AW_array)+1)    #De juiste randen instellen
plt.ylim (0, max(aantallen)+10)  #De juiste randen instellen
plt.legend()
plt.show ()
```

En nu we toch bezig zijn met twee verschillende deeltjes.... 

We kunnen twee "groepen" van deeltjes aanmaken, elk  met een andere massa. Als we dan de zwaartekracht aan zetten, dan zouden we verwachten dat de lichtere deeltjes boven komen "drijven".

```{exercise} Onderzoek dit vermoeden 🌶
:label: ex-brownian-5
- maak daartoe de box 2x zo hoog als breed
- verdubbel het totaal aantal deeltjes
- zet een artificieel grote zwaartekracht aan
```

```{solution} ex-brownian-5
Wat opvalt is dat, ten eerte de bolletjes naar boven exploderen aangezien kinetische energie toegevoegd blijft worden door $a$ en de bolletjes superveel interactie met elkaar gaan krijgen. Maar uiteindelijk gaan de zware bolletjes zich wel onder concentreren en de lichte boven.
```

```python
# Maken van de ParticleClass
#opnieuw gekopiëerd en gedefinieerd, nu met zwaartekracht (dus enige aanpassing is def update_position)...

class ParticleClass:
    # Het maken van het deeltje
    def __init__(self, m, v, r, R, c):
        self.m = m                         
        self.v = np.array(v, dtype=float)  
        self.r = np.array(r, dtype=float)  
        self.R = R  
        self.c = c

    # Het updaten van de positie, nu met zwaartekracht
    def update_position(self):
        self.r += self.v * dt + 1/2 * np.array([0, -a]) * dt**2
        self.v[1] -= a * dt
              
    # Harde wand van een rechthoekige box (breedte x hoogte)
    def boxcollision(self):
        half_w = Box_width / 2
        half_h = Box_highth / 2
        if abs(self.r[0]) + self.R > half_w:
            self.v[0] = -self.v[0]                                # Omdraaien van de snelheid
            self.r[0] = np.sign(self.r[0]) * (half_w - self.R)    # Zet terug net binnen box
        if abs(self.r[1]) + self.R > half_h:
            self.v[1] = -self.v[1]
            self.r[1] = np.sign(self.r[1]) * (half_h - self.R)
            
    @property
    def momentum(self):
        return self.m * self.v
    
    @property
    def kin_energy(self):
        return 1/2 * self.m * np.dot(self.v, self.v)
```

```python
# Aanmaken van de randvoorwaarden en initiele condities
Box_highth = 60               #18x zoveel deeltjes dus een \sqrt{18} x (ongeveer 4.25) zo grote doos (want oppervlakt schaalt kwadratisch)
Box_width = 30               #60x30 = 1800 en 44**2 - 1935, dus zal zo ongeveer kloppen

# Particles
dt = 0.1
particles_light = []
particles_heavy = []
N = 720
v_0 = 1
a = 9.81

dt = 0.04

# Aanmaken van eerste groep deeltjes -- lichte deeltjes
for i in range(int(N/2)): 
    vx = np.random.uniform(-v_0,v_0)
    vy = np.random.choice([-1, 1])*np.sqrt(v_0**2-vx**2)        
    pos = (Box_width/2)*np.random.uniform(-1,1), (Box_highth/2)*np.random.uniform(-1,1)
    particles_light.append(ParticleClass(m=1.0, v=[vx, vy], r = pos, R=.4,c='red')) 

# Aanmaken van tweede groep deeltjes -- zware deeltjes
for i in range(int(N/2)): #Aantal x repeats 1 minder gemaakt om particle [0] een licht deeltje te maken.
    vx = np.random.uniform(-v_0,v_0)
    vy = np.random.choice([-1, 1])*np.sqrt(v_0**2-vx**2)        
    pos = (Box_width/2)*np.random.uniform(-1,1), (Box_highth/2)*np.random.uniform(-1,1)
    particles_heavy.append(ParticleClass(m=20.0, v=[vx, vy], r = pos, R=.4,c='blue'))  #Let op! R van .5 naar .4 verandert omdat de deeltjes niet fysiek botsten, nu wel.


```

```python
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from IPython.display import HTML
from matplotlib.animation import FFMpegWriter

particles = particles_light + particles_heavy

# ---- figure setup ----
fig, ax = plt.subplots()
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_xlim(-Box_width/2, Box_width/2)
ax.set_ylim(-Box_highth/2, Box_highth/2)
ax.set_aspect('equal')

# twee groepen, twee kleuren
dots_light, = ax.plot([], [], 'o', color='red',  ms=3.5, label='licht (m=1)')
dots_heavy, = ax.plot([], [], 'o', color='blue', ms=3.5, label='zwaar (m=20)')
ax.legend(loc='upper right')


def init():
    dots_light.set_data([], [])
    dots_heavy.set_data([], [])
    return dots_light, dots_heavy

def update(frame):

    for p in particles:
        p.update_position()
        p.boxcollision()

    handle_collisions(particles)



    # ---- update alle deeltjes ----
    dots_light.set_data([p.r[0] for p in particles_light], [p.r[1] for p in particles_light])
    dots_heavy.set_data([p.r[0] for p in particles_heavy], [p.r[1] for p in particles_heavy])
   
   


    return dots_light, dots_heavy

ani = FuncAnimation(fig, update, frames=100, init_func=init, blit=True, interval=50)#let op! frames niet te hoog zetten, vind laptop niet zo leuk namelijk
HTML(ani.to_jshtml())


#writer = FFMpegWriter(
#     fps=30,
#     metadata=dict(artist='Jij'),
#     bitrate=5000)

# ani.save("deeltjes_hd.mp4", writer=writer, dpi=200)
#ani.save("deeltjes_met_zwaartekracht.gif", writer="pillow", fps=20)
```

```python

```
