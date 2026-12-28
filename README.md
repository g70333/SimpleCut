# SimpleCut

**Un logiciel de montage vidéo gratuit, pour Windows et Linux.** Il suffit pour couper trois clips de
vacances, et va jusqu'à l'étalonnage, aux nœuds, à la 3D et au son surround.

![SimpleCut : les médias à gauche, l'aperçu au centre, les réglages à droite, la timeline en bas](docs/images/montage.png)

- **Pas de cloud.** Montage, sous-titres et détourage se calculent sur le PC. Avec l'assistant, du texte
  part chez Anthropic si on choisit Claude, et rien si on choisit un modèle local.
- **La souris, un script ou une IA** pilotent le même montage, et Ctrl + Z annule tout ce qu'ils font.
- **Un PC peut en aider un autre** : un portable monte, la carte graphique du PC fixe calcule.

SimpleCut est un projet personnel, fait d'abord pour des proches. Il est partagé tel quel, sans assistance promise.

[Installer](#installer) · [Mode d'emploi](docs/mode-d-emploi.md) · [Raccourcis](docs/mode-d-emploi.md#raccourcis) ·
[Nouveautés](NOUVEAUTES.md) · [Licence](#licence)

## Installer

**Windows.** Télécharger `SimpleCut-…-installation.exe` depuis la
[page des versions](https://github.com/g70333/SimpleCut/releases), puis l'ouvrir. L'installateur n'est pas
signé : si Windows affiche « Windows a protégé votre ordinateur », cliquer sur « Informations
complémentaires », puis « Exécuter quand même ».

**Linux.** Il faut Python 3.11 ou plus récent et PortAudio. Télécharger `SimpleCut-…-source.zip` depuis la même
page, le décompresser, puis dans ce dossier :

```sh
sudo apt install libportaudio2
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/simplecut
```

**Windows, depuis le code.** Installer [Python 3.11 ou plus récent](https://www.python.org/downloads/), décompresser la
même archive, puis double-cliquer sur `SimpleCut.bat`.

L'aperçu demande une carte graphique compatible OpenGL 3.3.

## Premier montage

1. Glisser des vidéos, des photos et une musique dans la fenêtre, puis sur la timeline.
2. **Espace** lit, **S** coupe, **Suppr** retire le clip choisi et la suite se recale.
3. **T** ajoute un titre, **X** une transition.
4. **Ctrl + E** exporte la vidéo.

Tous les raccourcis se changent avec **F1**.

## Ce qu'il sait faire

| | |
| --- | --- |
| **[Montage](docs/mode-d-emploi.md#gestes-sur-la-timeline)** | Pistes multiples, recalage automatique, images clés, vitesse variable, séquences imbriquées, 19 transitions, modèles |
| **[Texte](docs/mode-d-emploi.md#montage-par-le-texte)** | Sous-titres automatiques, silences retirés, passages coupés en supprimant des mots |
| **[Couleur](docs/mode-d-emploi.md#couleur)** | Roues, courbes, tables de couleurs (LUT), réglages limités à une zone, scopes |
| **[Effets](docs/mode-d-emploi.md#effets)** | 22 effets combinables, [nœuds](docs/mode-d-emploi.md#nœuds), titres avec 21 polices fournies |
| **[Détourage](docs/mode-d-emploi.md#fond-vert)** | Fond vert, sujet détouré sans fond vert, [suivi](docs/mode-d-emploi.md#suivi) d'un élément, visage flouté |
| **[3D](docs/mode-d-emploi.md#3d)** | Clips dans l'espace, caméra, lumières, titres en relief, objets `.glb` et `.gltf` |
| **[Marionnette](docs/mode-d-emploi.md#marionnette)** | Un personnage tiré d'une seule image, qu'on fait bouger en tirant ses mains, ses pieds ou sa tête |
| **[Scène 3D](docs/mode-d-emploi.md#scène-3d)** | Des dizaines de décors en profondeur, une caméra qui les traverse, une vidéo au bout |
| **[Mes effets](docs/mode-d-emploi.md#mes-effets)** | Un effet fait une fois se pose sur n'importe quel clip, s'adapte à sa durée et s'envoie en un fichier |
| **[Son](docs/mode-d-emploi.md#son)** | 23 effets, console de mixage, sons rangés par dossiers, voix au micro, rythme repéré, surround 5.1 et 7.1 |
| **[Export](docs/mode-d-emploi.md#vitesse-dexport)** | 53 formats, taille et durée estimées avant de lancer, file d'attente, conversion par lots |
| **[À plusieurs](docs/mode-d-emploi.md#monter-à-plusieurs)** | Montage partagé en direct, [calculs confiés à un autre PC](docs/mode-d-emploi.md#confier-les-calculs-à-un-autre-pc), connexions chiffrées |

![Un plan au crépuscule dans la page Couleur, avec l'oscilloscope et le vecteurscope](docs/images/couleur.png)

![L'éditeur de nœuds : le masque limite la couleur à une partie de l'image](docs/images/noeuds.png)

## Scripts

**Ctrl + P** ouvre un éditeur avec des exemples et la référence complète.

```python
rush = project.add("interview.mp4")
clip = timeline.add(rush[10:95])  # de 10 s à 95 s
clip.remove_silences(level=-40, shortest=0.6)
timeline.title("Bonjour", start=1, duration=3)
project.export("vlog.mp4", size=1080)
```

Les scripts, l'export et la conversion marchent aussi [sans interface](docs/mode-d-emploi.md#exporter-sans-interface).
Un script a les droits de tout programme lancé sur le PC : n'exécuter que ceux de confiance.

## Limites actuelles

- Pas d'export en HDR : une vidéo HDR est convertie en couleurs ordinaires.
- Le suivi ne reconnaît pas les visages : un visage qui se tourne de profil peut être perdu.
- Le flou de mouvement se règle à la main : il ne suit pas ce qui bouge dans l'image. Le suivi, lui,
  suppose que le clip suivi est à plat.
- Le surround n'a pas de hauteur : ni Dolby Atmos, ni enceintes au plafond.
- En 3D, les lumières ne font pas d'ombre portée. Les objets compressés (Draco, meshopt) et les textures KTX2 ne sont pas lus.
- La taille et la durée estimées d'un export sont approximatives.
- Le 16K demande environ 8 Go de mémoire libre. Certains formats s'arrêtent avant, et le disent.
- D'une photo HEIC prise en rafale ou en relief, seule l'image principale est lue.

## Licence

SimpleCut est gratuit et son code est public, sous [licence Apache 2.0 avec la condition Commons
Clause](LICENSE).

- Chacun peut l'utiliser, le modifier et le distribuer gratuitement, en gardant le nom de l'auteur.
- Personne ne peut le vendre.
- Les vidéos faites avec SimpleCut appartiennent à ceux qui les font, qui peuvent les vendre ou les
  monétiser.

Le détail et les bibliothèques utilisées sont dans [NOTICE.md](NOTICE.md).

Auteur : Gaëtan Lecolloëc ([g70333](https://github.com/g70333)).

## Développer

```sh
pip install -e .[dev]
ruff check .
pytest
```

| Dossier | Contenu |
| --- | --- |
| `core` | projet immuable, moteur de commandes, partage des actions, fichier `.scut` (SQLite) |
| `media` | décodage de l'image et du son, effets sonores, rythme et mixage |
| `render` | moteur de rendu OpenGL, le même pour l'aperçu et l'export |
| `motion` | suivi d'un élément de l'image, dans un processus séparé |
| `playback` | lecture en temps réel, calée sur l'horloge du son, et enregistrement du micro |
| `export` | tâche d'export décrite en JSON, dans un processus séparé |
| `server` | calculs confiés à un autre PC, montages partagés, appairage et envoi des fichiers |
| `ui` | interface PySide6 |

Toute modification du projet passe par `Engine.run` (`simplecut/core/commands.py`). Pour ajouter une action,
on y écrit une fonction décorée par `@command` : elle devient annulable et rejouable sans rien faire d'autre.
