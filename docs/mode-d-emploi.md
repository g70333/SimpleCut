# Mode d'emploi de SimpleCut

Chaque partie se lit seule. Pour installer SimpleCut, voir la [présentation](../README.md).

- **Commencer** : [premier montage](#premier-montage), [accueil et modèles](#accueil-et-modèles)
- **Monter** : [gestes sur la timeline](#gestes-sur-la-timeline), [plusieurs clips à la fois](#plusieurs-clips-à-la-fois), [montage par le texte](#montage-par-le-texte), [sous-titres automatiques](#sous-titres-automatiques), [vitesse et ralentis](#vitesse-et-ralentis)
- **Image** : [couleur](#couleur), [titres et polices](#titres-et-polices), [effets](#effets), [nœuds](#nœuds), [fond vert](#fond-vert), [détourer sans fond vert](#détourer-sans-fond-vert), [suivi](#suivi), [marionnette](#marionnette), [3D](#3d), [scène 3D](#scène-3d), [mes effets](#mes-effets), [proxies](#proxies), [vidéos HDR](#vidéos-hdr)
- **Son** : [son](#son)
- **Exporter** : [vitesse d'export](#vitesse-dexport), [exporter sans interface](#exporter-sans-interface)
- **Automatiser** : [assistant](#assistant), [scripts](#scripts)
- **Plusieurs PC** : [confier les calculs à un autre PC](#confier-les-calculs-à-un-autre-pc), [monter à plusieurs](#monter-à-plusieurs)
- **Référence** : [raccourcis](#raccourcis), [mises à jour](#mises-à-jour)

## Premier montage

1. Glisser des vidéos, des photos et des sons dans la fenêtre, ou les choisir avec Ctrl + I.
2. Les glisser de la liste des médias vers la timeline.
3. Espace lance la lecture. **S** coupe à la tête de lecture, **Suppr** retire le clip choisi et la suite
   se recale. **Q** et **D** suppriment d'un coup ce qui est à gauche ou à droite de la tête.
4. **T** ajoute un titre, **X** une transition sur la coupe la plus proche.
5. Le panneau de droite règle ce qui est choisi : image, couleur, effets, son. Le losange à côté d'un
   réglage pose une image clé, pour qu'il change au fil du temps.
6. Ctrl + S enregistre le projet, dans un fichier `.scut`. Ctrl + E l'exporte en vidéo.

Ctrl + Z annule chaque action. Le projet garde le chemin des médias, pas une copie : ne pas les déplacer
ni les supprimer avant la fin du montage.

## Accueil et modèles

L'écran d'accueil s'ouvre au lancement, avec Ctrl + Maj + O, ou par l'icône de maison. La case en bas
de la fenêtre évite qu'il s'ouvre au lancement : SimpleCut démarre alors sur un montage vide.

- **Dernier ouvert** : reprend le montage là où il a été enregistré.
- **Nouveau montage** : vide, vertical, ou d'après un modèle. Le vertical est en 9:16, à la
  définition du premier rush (720p, 1080p, 4K…). Elle se change dans l'onglet Projet.
- **Montages enregistrés** : ceux déjà ouverts ou enregistrés sur ce PC, leurs voisins de dossier, et
  ceux de Documents, Vidéos et Bureau. L'image est celle que montrait l'aperçu à l'enregistrement.

« Créer un modèle à partir de » suivi du nom du montage ouvert en fait un point de départ réutilisable. Un montage créé
d'après lui s'ouvre sans nom : le modèle ne change pas. Il suffit alors de remplacer les plans, par
un clic droit, « Remplacer par ». Un clic droit sur un montage enregistré en fait aussi un modèle.

Retirer un montage de la liste ne supprime pas son fichier. Un modèle garde le chemin de ses médias,
pas une copie : il a besoin qu'ils restent en place.

## Gestes sur la timeline

- Image clé (losange) : cliquer pour la choisir, Ctrl ou Maj + clic pour en choisir plusieurs, glisser
  pour déplacer, Suppr pour effacer, clic droit pour l'allure ou la courbe.
- Fondu : glisser le rond en haut à gauche ou à droite du clip. Double-clic : aucun fondu.
- Volume : glisser la ligne du clip son. Ctrl + clic sur la ligne : image clé. Double-clic : 0 dB.
- Repère : cliquer pour le choisir, glisser pour le déplacer, Suppr pour le retirer, double-clic pour le
  nommer. Maj + glisser dans la règle, ou Ctrl + clic, en choisit plusieurs. Le clic droit peut tous les
  retirer.
- Près du bord, un geste fait défiler la timeline.

Clic droit sur un plan, « Remplacer par » : une autre photo ou une autre vidéo prend sa place, avec
la même durée, les mêmes mouvements et les mêmes transitions. Le menu propose les médias choisis dans la
liste, ou un fichier.

## Plusieurs clips à la fois

Un cadre tracé dans le vide choisit plusieurs clips. Avec Ctrl, il s'ajoute à la sélection. Tout ce
qu'on fait ensuite à l'un d'eux vaut pour les autres :

- déplacer et rogner sur la timeline, fondus, volume, transitions, suppression
- position, taille et rotation dans l'aperçu, même pour ceux que la tête de lecture ne montre pas
- réglages du panneau de droite, style des titres

Dans l'aperçu et sur la ligne de volume, chacun garde son écart avec les autres. Le panneau de
droite, lui, donne la même valeur à tous. Un simple clic sur un clip ne garde que lui.

Dans la liste des médias aussi, plusieurs éléments se choisissent, puis se glissent ensemble.

## Montage par le texte

L'onglet Texte, à côté des médias, affiche ce qui se dit dans le montage. Cliquer sur un mot y amène
la lecture. Sélectionner des mots puis appuyer sur Suppr retire le passage, et la suite se recale.

## Sous-titres automatiques

Ctrl + T transcrit le son du montage et pose les sous-titres sur leur propre piste, où chacun se
modifie comme un titre. Ils s'enregistrent aussi en .srt ou en .vtt.

Rien n'est envoyé : le calcul se fait sur le PC, avec faster-whisper. La première utilisation
télécharge ce module et le modèle choisi, de 0,5 à 3,1 Go, plus environ 1,3 Go de bibliothèques
NVIDIA sous Windows si une carte compatible est présente.

## Vitesse et ralentis

Panneau de droite, onglet Image ou Son, partie Vitesse. Une valeur suffit pour accélérer ou ralentir tout le clip.
Pour que la vitesse change en cours de route, cocher « Vitesse variable » : une courbe apparaît. De
gauche à droite, c'est le contenu du clip ; plus la courbe est haute, plus il va vite.

- Tirer un point change la vitesse et l'endroit. Un double-clic sur la courbe ajoute un point, un
  double-clic sur un point le retire. Un clic à côté des points y amène la tête de lecture.
- « Ralentir à la tête de lecture » pose un ralenti à 25 % sur l'image affichée. L'aperçu reste sur elle.
- « Courbes prêtes » remplace la courbe par un départ courant, à retoucher ensuite.
- « Passer en douceur d'un point à l'autre » arrondit les changements. Décoché, ils sont en ligne droite.
- « Garder la hauteur du son » évite une voix aiguë quand le clip accélère, ou grave quand il ralentit.

La courbe suit le contenu, pas la timeline : un ralenti reste sur le même geste quand la durée du clip
change. Avec le recalage automatique, la suite du montage avance ou recule d'autant.

### Images intermédiaires

Une vidéo à 30 images par seconde ralentie à 25 % répète chaque image quatre fois : le mouvement
saccade. « Calculer des images intermédiaires », sous la vitesse, remplace ces répétitions par de
nouvelles images. Une IA les calcule entre deux vraies images qui se suivent, sans rien inventer avant
ni après. Les originaux ne changent pas.

- Le bouton apparaît quand le clip choisi répète des images. Il agit sur toute la sélection.
- Seuls les passages lents sont calculés, une fois, puis gardés sur le disque. Une coupe ou un
  déplacement ne demande rien de plus. Si la vitesse ou la durée change, « Recalculer » apparaît.
- Une coupe à l'intérieur du fichier n'est jamais mélangée, et les images qu'un jeu répète sont sautées.
- Sans carte graphique, compter plusieurs secondes par image en 1080p. « Calculer sur », dans la
  fenêtre des serveurs, confie ce travail à un autre PC.
- Un objet qui traverse l'écran en deux ou trois images, ou qui passe derrière un autre, peut se
  déformer. « Retirer les images intermédiaires » rend alors le ralenti d'origine.

Le premier calcul télécharge le modèle RIFE 4.25 (licence MIT) et onnxruntime, s'il n'y est pas déjà.

## Couleur

![Étalonnage d'un plan, avec les scopes](images/couleur.png)

L'onglet Couleur étalonne les plans choisis, du plus simple au plus précis :

- **Lumière et teinte** : la pipette équilibre l'image à partir d'un point qui devrait être gris ou
  blanc.
- **Roues** : tirer le point colore les ombres, les tons moyens, les hautes lumières ou tout l'ensemble,
  et le curseur en change le niveau. Maj ralentit le geste, un double-clic rétablit.
- **Courbes** : cliquer sur la ligne ajoute un point, le tirer dehors le retire. Les trois dernières
  agissent selon la teinte, par exemple pour ne raviver que les rouges. La pipette pose le point qui
  correspond à la couleur cliquée dans l'image.
- **Table de couleurs** : un fichier .cube, choisi dans la liste ou glissé dans la fenêtre. Survoler un
  nom de la liste montre son effet.

« Voir sans étalonnage » montre l'original tant que le bouton est tenu. Pour donner les couleurs d'un
plan à d'autres : Ctrl + C, choisir les autres, Ctrl + Alt + V. Tout s'anime par images clés, sauf les
courbes et le choix de la table.

### Zones

Le bouton + ajoute une zone, pour ne régler qu'une partie de l'image : une ellipse, un rectangle, un
dégradé, une couleur, une vignette ou un masque tout prêts. Tous les réglages de la page sont alors ceux
de la zone choisie, et l'onglet Tout revient à l'ensemble.

- **Forme** : la déplacer, l'étirer et la tourner dans l'aperçu. Le point intérieur règle la douceur du
  bord. Maj garde les proportions, Ctrl tourne sans s'arrêter aux angles ronds. La forme suit l'image
  quand le plan est déplacé, agrandi ou retourné. K pose une image clé de sa place, et Suppr retire la
  zone tant que la souris n'est pas allée sur la timeline.
- **Couleurs visées** : la pipette choisit une couleur dans l'image, et avec Maj l'ajoute aux
  précédentes. Tirer les bords des trois barres ajuste les teintes, les saturations et les luminosités.
  Forme et couleurs se combinent, par exemple pour un visage sans le décor de la même couleur.
- **Flouter** cache un visage ou un texte. La zone Flou toute prête sert à cela, et peut suivre ce
  qu'elle entoure : voir Suivi.
- **Effacer** rend transparent ce que prend la zone. Le masque tout prêt fait l'inverse : il ne garde
  que l'intérieur de la forme.
- **Montrer la zone** éteint le reste de l'image, pour voir ce qui est choisi. L'export n'en tient
  jamais compte.

L'onglet Scopes, à gauche, mesure l'image affichée : les niveaux, les couleurs avec le repère des teintes
de peau, et leur répartition. L'export refait exactement le même calcul que l'aperçu.

## Titres et polices

La touche T pose un titre. Son texte, sa police et son style se règlent dans l'onglet Image.

- La liste des polices montre chacune avec son propre dessin. La survoler l'essaie sur le titre, un clic la
  garde, Échap rend celle d'avant. Les dernières choisies restent en haut.
- 21 polices libres sont fournies, pour que les titres soient les mêmes sous Windows et sous Linux. Celles
  du PC sont proposées aussi.
- Pour en ajouter une, glisser son fichier .ttf ou .otf dans la fenêtre. Sur un autre PC, l'ajouter aussi :
  « absente » s'affiche à côté du nom d'une police qui manque.
- **Style** ne propose que les graisses dessinées par la police. **AA** met tout en capitales sans changer
  le texte. **Lettres** et **Lignes** règlent les écarts.

Les polices fournies sont sous licence SIL Open Font License ou Apache 2.0, jointe à chacune dans
`simplecut/fonts`.

## Effets

Dans l'onglet Effets, le bouton + ajoute un effet à l'image ou au titre choisi. Seuls les effets utilisés
montrent un curseur. Ils se combinent et s'animent par images clés.

| Famille | Effets |
| --- | --- |
| Objectif | aberration chromatique, déformation, flou d'objectif, miniature, vignette |
| Flous | flou, flou de mouvement, flou de zoom, netteté |
| Lumière | lueur, halation, reflets anamorphiques, rayons |
| Style | glitch, couleurs décalées, écran cathodique, pixels, affiche, trame, trait, grain, tremblement |

Survoler un nom du menu explique ce qu'il fait. Le haut du menu propose des mélanges tout prêts : Cinéma,
Pellicule, Vieille cassette, Bande dessinée… **Impact**, **Glitch bref** et **Accélération** partent de la
tête de lecture et s'effacent d'eux-mêmes en une demi-seconde : les poser sur un coup, une mort ou un
temps de la musique. La flèche retire tous les effets, images clés comprises.

Les effets d'objectif partent du centre du cadre, et une lueur dépasse du titre qui l'émet. Pour donner un
effet à plusieurs pistes ensemble, en faire d'abord une séquence.

## Nœuds

![Éditeur de nœuds à côté de la timeline](images/noeuds.png)

Maj + N ouvre le graphe du clip choisi, à côté de la timeline. L'image part de **Clip**, traverse les
nœuds de gauche à droite et arrive au **Résultat**. Un clip sans nœud marche comme avant : le graphe sert
quand l'ordre des étapes compte, pour limiter un effet à un endroit, ou pour mélanger deux versions de
la même image.

| Nœud | Ce qu'il fait |
| --- | --- |
| Couleur | tout l'étalonnage : roues, courbes, LUT |
| Effets | les effets de l'onglet Effets, sauf le tremblement, qui bouge le clip entier |
| Masque | une forme, des couleurs de l'image, ou les deux. Se branche sous un autre nœud pour le limiter |
| Mélange | pose une image sur une autre, avec 9 modes : addition, produit, incrustation… |
| Découpe | ne garde que ce que prend le masque, le reste devient transparent |
| Fond vert | retire une couleur de fond, trouvée dans l'image |
| Placement | déplace, agrandit et tourne l'image à l'intérieur du clip |
| Couleur unie | un aplat, à mélanger ou à découper |

- **Ajouter** : le bouton, un clic droit ou un double clic dans le vide. Le nouveau nœud se place à la suite
  de celui qui est choisi. Un masque se branche tout seul sur lui.
- **Relier** : tirer un lien depuis la droite d'un nœud jusqu'à un autre. Lâché dans le vide, il propose le
  nœud à créer. Pour débrancher, tirer le lien par son arrivée et le lâcher.
- **Régler** : choisir le nœud, ses réglages sont dans l'inspecteur, avec leurs images clés.
- **Regarder** : l'œil d'un nœud montre l'image à cette étape. Un masque se voit en blanc et noir.
- **Se déplacer** : la molette zoome, le bouton du milieu déplace la vue. Suppr retire les nœuds choisis,
  et leurs voisins se relient entre eux.

Avec plusieurs clips choisis, tout geste agit sur ceux dont le graphe est relié pareil. Les réglages du
clip lui-même (couleur, zones, détourage) passent avant les nœuds, et ses effets après.

## Fond vert

Poser le plan sur une piste au-dessus du décor, puis, dans l'onglet Effets, choisir **Fond vert**.
La couleur du fond est trouvée dans l'image. Un fond bleu, ou d'une autre couleur vive, marche aussi.
« Pipette » la prend d'un clic dans l'image, « Détecter » la cherche à nouveau. **Aucun** remet tout en
place.

- **Nettoyer le fond** efface ce qu'il en reste, **Remplir le sujet** bouche les trous. Afficher le
  **Masque** aide à les repérer : en blanc ce qui reste de l'image, en noir ce qui est retiré.
- **Ôter le reflet** retire la lueur verte que le fond laisse sur la peau et les vêtements.
- **Resserrer le bord** enlève un liseré, mais aussi les cheveux les plus fins. **Adoucir le bord**
  l'estompe.

Pour un projecteur, un pied de caméra ou un fond trop petit, ajouter une zone Masque autour du sujet.

Le résultat est meilleur si le fond est éclairé partout pareil, et le sujet à distance. Ce qui est du
même vert que le fond disparaît avec lui. En ProRes 4444, WebM ou PNG, la case « Garder le fond
transparent » exporte le sujet seul.

## Détourer sans fond vert

Dans l'onglet Effets, choisir **Sujet** puis « Détourer le sujet » garde la personne, l'animal ou l'objet principal et retire le
décor, sans fond vert. Marche sur les vidéos et les photos, et sur plusieurs clips à la fois. Le montage
continue pendant le calcul, qui se fait sur ce PC : aucune image n'est envoyée.

- **Rapide** suffit pour une personne bien visible. **Précis** suit mieux les bords et garde les objets
  tenus en main, mais demande environ dix fois plus de calcul.
- La première fois, environ 0,2 Go se télécharge. Sous Windows le calcul passe par la carte graphique.
  Sous Linux il passe par le processeur : compter environ une seconde par image en Rapide et dix en
  Précis, donc ne détourer que le passage utile, une fois coupé.
- Les réglages du bord sont ceux du fond vert. Afficher le **Masque** montre ce qui est gardé.
- Un clip rallongé de plus d'une seconde montre à nouveau son décor à cet endroit : « Refaire le
  détourage ».

Pour passer un titre **derrière** quelqu'un : poser une copie du plan sur une piste au-dessus du titre, et
détourer cette copie.

Le modèle choisit lui-même le sujet. S'il garde quelque chose en trop, ajouter une zone Masque autour de
ce qu'il faut garder. Les masques sont gardés dans le dossier de données de SimpleCut, pas dans le projet :
sur un autre PC, refaire le détourage.

Modèles : IS-Net (licence Apache 2.0) et BiRefNet (licence MIT).

## Suivi

Le suivi accroche ce qui est choisi à un élément qui bouge dans un clip vidéo : il se déplace, grandit
et tourne avec lui. Il se trouve dans l'onglet Effets.

- **Un titre ou un clip posé par-dessus** : le placer là où il doit aller par rapport à l'élément,
  « Suivre un élément », puis entourer cet élément dans l'image. Plusieurs clips choisis suivent
  ensemble.
- **Une zone** : la poser sur l'élément, puis « Suivre ce que la zone entoure ».

Décocher Taille ou Rotation pour ne garder que le déplacement. Le résultat est une suite d'images clés
ordinaires, modifiables, et un seul Ctrl + Z l'annule.

Le suivi marche mieux sur un détail net et contrasté, entouré au plus près. Un élément caché un moment est
retrouvé quand il revient, et la durée de son absence est affichée. Au-delà de 5 secondes, la recherche
s'arrête. Pour cacher une information privée, revoir tout le passage avant de publier.

## Marionnette

Un personnage pris dans une seule image peut bouger les bras, les jambes et la tête : l'image se tord
comme du caoutchouc entre les points posés dessus.

![Un personnage animé avec une marionnette](images/marionnette.png)

1. Prendre un PNG transparent, ou [détourer le personnage](#détourer-sans-fond-vert). Sans détourage, le
   décor se tord avec lui.
2. Onglet **Effets**, section Marionnette, **Animer le corps**.
3. **Poser un squelette complet** cherche les articulations du personnage et y place jusqu'à 16 points. Sur
   un buste, il ne pose que ce qui se voit. Vérifier, et tirer sur son articulation un point mal placé.
   Si aucun corps n'est reconnu, un squelette debout est posé, à ajuster. Pour un animal, un objet ou une autre pose, cliquer sur l'image :
   chaque nouveau point se relie au point choisi et forme un os. Cliquer de nouveau sur le point choisi
   permet de poser un point relié à aucun autre.
4. **Faire bouger**, puis tirer un point. Une main ou un pied entraîne le coude ou le genou. Un point au
   milieu d'un membre tourne autour du précédent. Un point relié à aucun autre, comme le bassin, déplace
   tout ce qui le suit.
5. Chaque geste pose une image clé à la tête de lecture. Avancer dans le clip et tirer encore : le
   mouvement se fait entre les deux. Les images clés se déplacent et se retouchent comme les autres, sur
   la timeline et dans l'onglet Animation.

**Donner un mouvement** anime le personnage d'un clic, à partir de la tête de lecture : respirer, balancer
la tête, saluer, danser, sauter. Le même menu enregistre le mouvement du personnage choisi, pour le donner
ensuite à un autre, dans ce montage ou dans le suivant. Les bras et les jambes prennent les mêmes
directions, même si l'autre personnage ne se tient pas pareil au départ. Un mouvement passe d'un personnage
à l'autre par le nom des points : un squelette posé tout seul les a déjà, et un point posé à la main se
nomme dans la liste sous l'aide.

La recherche des articulations se fait sur le PC. La première fois, elle télécharge environ 35 Mo : le
modèle BlazePose de MediaPipe (licence Apache 2.0) et onnxruntime, s'il n'y est pas déjà.

- Maj + clic, ou un rectangle tracé à côté des points, en choisit plusieurs. Ils bougent ensemble, et
  Suppr les retire tous quand « Placer les points » est choisi.
- **Revenir à la pose de départ** redresse le personnage à la tête de lecture seulement.
- **Détacher un membre** : entourer un bras posé devant le torse, sinon il entraîne le torse avec lui. Le
  trou se rebouche avec les couleurs du bord, ce qui convient aux surfaces unies. Un motif ou un visage
  derrière le bras ne se devine pas.
- **Animer d'après le son** (Maj + B) propose l'angle de chaque point : la tête hoche sur la batterie, un
  bras bat sur les basses.
- Un geste très large étire l'image. Le personnage ne se tourne pas de profil : une seule image ne montre
  pas l'autre côté.
- Le personnage reste un clip : couleur, effets, lumières et [Scène 3D](#scène-3d) s'y ajoutent.

## 3D

Tout clip, photo ou titre se tourne dans l'espace : dans l'onglet Image, **Profondeur**, **Bascule** et
**Pivot**. Dans l'aperçu, Alt + tirer le clip le tourne. Tout s'anime par images clés.

Le bouton cube, au-dessus de la timeline, ajoute une **caméra** ou une **lumière**. Ce sont des clips
comme les autres : ils se coupent, se déplacent et s'animent. Ils agissent sur les clips choisis à ce
moment, ou sans choix, sur tout sauf les titres. La case **Vu par la caméra et les lumières**, dans
l'onglet Image, y fait entrer un clip ou l'en sort : un sous-titre ou un logo reste ainsi en place.

- **Caméra** choisie : tirer dans l'aperçu tourne autour de la scène, Maj + tirer la déplace, la molette
  avance. Avec plusieurs caméras, celle de la piste du dessus filme : couper d'un clip caméra à l'autre
  change de point de vue.
- **Lumière** choisie : la tirer dans l'aperçu. Sa profondeur, sa couleur, sa puissance et sa portée sont
  dans l'inspecteur. Jusqu'à 8 à la fois.
- Les clips de l'espace qui se suivent sur les pistes se cachent selon leur profondeur, et non selon
  l'ordre des pistes. Deux clips qui se croisent se traversent.

**Titres en relief** : dans les réglages du titre, **Relief** donne une épaisseur aux lettres. La pastille
à côté choisit la couleur des côtés, **Biseau** taille les arêtes et **Métal** les fait briller. Le contour,
le fond et l'ombre du titre restent utilisables. En bougeant **Pivot**, le relief se voit de côté.

**Objets 3D** : le bouton cube, puis « Ajouter un objet 3D », ou glisser le fichier dans la fenêtre. Les
formats sont .glb et .gltf, que savent enregistrer Blender et Blockbench. Un .gltf a ses textures à côté
de lui : les garder ensemble. L'objet se tourne, s'anime et reçoit effets, couleurs et nœuds comme un clip.
Sans lumière dans la scène, un éclairage de studio s'en charge. Un objet importé reste dans sa pose de
repos : ses animations internes ne sont pas lues.

Un plan filmé qui tourne montre ses bords : l'agrandir, ou poser un décor derrière.

## Scène 3D

L'onglet **Scène 3D**, en haut, à côté de **Montage**, ouvre un espace à part : des images posées l'une
derrière l'autre, une caméra, des lumières. La scène terminée se place dans le montage comme un clip.

![L'onglet Scène 3D](images/scene-3d.png)

Pour une caméra qui traverse des décors jusqu'à une vidéo :

1. **Scène 3D**, puis **Ajouter**, « Images ou vidéos… » : choisir tous les décors d'un coup. Des PNG
   transparents laissent voir ce qui est derrière.
2. **Ajouter**, « Emplacement vidéo » : l'écran que chaque clip du montage remplira.
3. **Répartir en profondeur** : les images se rangent dans l'ordre de leurs noms, l'emplacement vidéo au
   fond. **Écart** les éloigne, **Hasard** rend les distances irrégulières. 100 % vaut la hauteur du cadre.
4. **Animer la caméra à travers les couches** : elle part de la première et s'arrête quand l'emplacement
   vidéo remplit l'image. Les images clés se déplacent ensuite sur la timeline.
5. Dans l'onglet **Montage**, clic droit sur un clip, « Filmer dans une scène ». Le clip garde sa place, sa
   durée, son son et ses réglages. La même scène sert à d'autres clips.

**Vue libre** regarde la scène de l'extérieur, avec l'image de la caméra dans un coin. Tirer tourne autour,
clic droit ou Maj + tirer fait glisser, la molette avance. Un clic choisit un élément, puis le tirer le
déplace : de face en largeur et en hauteur, de côté en profondeur, d'en haut au ras du sol. **Vue de la
caméra** montre ce que verra le montage.

- La liste de gauche contient tous les éléments, avec leur profondeur. Un clic sur « Couches » les choisit
  toutes : un réglage de l'inspecteur agit alors sur toutes. Avec plusieurs couches choisies, « Répartir »
  n'agit que sur elles.
- **Effacer les couches que la caméra frôle** les fond juste avant leur passage, au lieu de les laisser
  emplir l'image.
- **Placer dans le montage** ajoute la scène seule à la fin du montage. Un emplacement vidéo vide est gris.
- Dans le montage, un double-clic sur une scène la rouvre. Un clic droit ouvre la vidéo filmée, ou la sort
  de la scène. Si le clip dure plus que la scène, la dernière image de la scène reste jusqu'au bout.
- Le menu du nom, en haut à gauche, passe d'une scène à l'autre, la renomme ou en crée une.
**Un son dans la scène** s'entend depuis la caméra : plus il est loin, plus il est faible, et il vient de
la gauche, de la droite ou de l'arrière selon sa place.

1. **Ajouter**, « Son… » : il se pose au milieu du cadre, à la tête de lecture. Un haut-parleur le montre
   dans la vue libre, et se tire à la souris comme une lumière.
2. Pour qu'il se déplace, poser des images clés sur **Horizontal**, **Vertical** et **Profondeur**, page Son
   de l'inspecteur. La vue libre dessine son trajet.
3. Ou choisir un élément dans **Attaché à** : le son prend sa place et suit ses mouvements. Une balle qui
   traverse la salle emporte ainsi son sifflement.

- **Portée** : la distance jusqu'à laquelle le son garde toute sa force. 100 % vaut la hauteur du cadre.
- **Effet Doppler** : le son monte quand il approche et descend quand il s'éloigne. À 100 %, une scène se
  comporte comme si le cadre mesurait 2 mètres de haut. Plus de 100 % l'exagère, 0 % le retire.
- En stéréo, un son placé derrière la caméra garde seulement son côté. Il passe vraiment derrière en 5.1 et
  en 7.1.
- « Entendu depuis la caméra » place aussi un son déjà monté. À laisser décoché pour une musique ou une voix off.

Beaucoup de grandes images demandent de la mémoire : 50 couches en Full HD en prennent environ 2 Go.

## Mes effets

Un effet enregistré est un ensemble de réglages, d'images clés, de titres, de calques, de lumières ou de
sons, à reposer d'un geste sur d'autres clips, dans tous les projets.

**En créer un.** Régler et animer un clip, avec au besoin des titres ou des images au-dessus. Choisir le
tout, puis clic droit, « Enregistrer comme effet… ». La vidéo de la piste la plus basse devient la partie
à remplir : l'effet montrera à sa place celle du clip qui le reçoit. Sans vidéo parmi les clips choisis,
l'effet se pose au-dessus du montage. Une scène 3D s'enregistre avec le bouton du même nom, dans l'onglet
Scène, et son emplacement vidéo est la partie à remplir.

La fenêtre propose les réglages qui font l'effet. Ceux qui sont cochés se changeront ensuite sur chaque
clip, sous le nom écrit à côté. Enregistrer sous un nom déjà pris remplace l'effet.

**Le poser.** Le glisser de l'onglet « Mes effets » sur un clip de la timeline, ou double-cliquer dessus
pour l'appliquer aux clips choisis. Déposé sur un clip choisi, il va à toute la sélection. Un clip peut en
porter plusieurs, l'un par-dessus l'autre.

**Sa durée.** L'effet prend celle du clip. Selon le choix fait à l'enregistrement, son début et sa fin
gardent leur rythme et seul le moment le plus calme s'allonge, ou tout l'effet s'étire. Si le clip change
de durée ensuite, « Adapter l'effet à la durée du clip » le recale.

**Le régler.** Panneau de droite, page Effets. Un réglage animé montre la force de son mouvement : 0 % le
supprime, 200 % le double. « Vitesse » change celle du début et de la fin. « Ouvrir l'effet » donne accès à
tout le reste. Ces changements ne concernent que les clips choisis. « Mettre à jour l'effet enregistré » les
garde pour les prochaines poses, sans rien changer aux clips déjà habillés. « Retirer l'effet » rend au clip
ce qu'il était.

**L'envoyer.** Dans « Mes effets », clic droit, « Enregistrer une copie à envoyer… ». Le fichier `.scfx`
contient l'effet et les images, vidéos et sons qu'il ajoute, jamais la vidéo du clip d'origine. Le
destinataire le glisse dans la fenêtre de SimpleCut. Les polices ajoutées à la main n'en font pas partie.

## Proxies

Un proxy est une copie légère d'une vidéo lourde (4K, 60 images par seconde…). L'aperçu la lit à la place
de l'original, et l'export lit toujours l'original.

- Clic droit sur un ou plusieurs médias : « Créer un proxy ». La fabrication avance en arrière-plan, son
  pourcentage s'affiche sous le média, et le montage continue pendant ce temps.
- Le bouton « Proxies », sous l'aperçu, revient aux originaux : utile pour juger de la netteté.
- Un proxy fait 540 lignes. Il garde les instants et les couleurs de l'original.
- Les proxies sont dans le dossier de données de SimpleCut, pas dans le projet. Si l'original change ou
  disparaît, son proxy ne sert plus.

## Vidéos HDR

Une vidéo HDR (téléphone récent, capture de jeu) se monte comme une autre. Ses couleurs sont converties
pour un écran ordinaire, dans l'aperçu comme à l'export : les tons moyens restent tels quels, et les
reflets sont ramenés sous le blanc au lieu d'être coupés. Formats reconnus : PQ (HDR10) et HLG. L'export
est toujours en couleurs ordinaires.

## Son

Page Son de l'inspecteur, pour un clip sonore ou plusieurs :

- « Voix claire » : graves coupés, bruit de fond réduit, niveau égalisé, aigus un peu relevés. Chaque
  réglage reste modifiable dessous.
- « Musique de fond » : la musique baisse de 12 dB quand une voix parle, puis remonte. Les voix sont les
  clips cochés « C'est une voix ». Si aucun ne l'est, la musique baisse sous tous les autres sons.
- Égaliseur à trois bandes et coupe-graves, réduction du bruit, compresseur.

La réduction du bruit écoute les moments calmes du clip : elle retire un souffle ou un ventilateur, pas
une musique ni une autre voix.

À l'export, « Volume » mesure tout le montage et le met au niveau attendu : -14 LUFS pour YouTube, -16
pour un podcast, -23 pour la télévision. Les crêtes sont retenues à -1 dB. Les préréglages YouTube le font
d'eux-mêmes.

### Effets sonores

Dans la page Son, « Effets sonores » empile des effets sur un clip ou sur toute la sélection. Le son les
traverse de haut en bas, et les flèches changent leur ordre. Presque tous les réglages s'animent avec des
images clés.

- **Espace** : réverbération, lieu enregistré, écho, autour de la tête, largeur stéréo
- **Fréquences** : égaliseur à courbe, filtre
- **Caractère** : saturation, vieille console, voix métallique, vocodeur, vieux disque
- **Hauteur** : plus grave ou plus aigu, avec un timbre réglable à part
- **Mouvement** : chœur, flanger, phaser, vibrato, trémolo, va-et-vient
- **Dynamique** : compresseur, porte de bruit, impact, limiteur

« Tout prêts » pose une suite entière à la place des effets du clip : téléphone, derrière un mur, sous
l'eau, cathédrale, monstre, robot, impact géant…

« Autour de la tête » se règle en tirant le point autour de la tête vue de dessus, et s'écoute au casque.
« Lieu enregistré » prend la résonance d'un vrai lieu à partir d'un fichier : un claquement de mains ou un
ballon qui éclate, enregistré sur place. Le fichier n'est pas copié dans le projet.

### Ranger ses sons

![Onglet Sons, avec les sons des dossiers choisis](images/sons.png)

L'onglet Sons, à gauche, montre les sons des dossiers choisis sur le PC : impacts, transitions, musiques…
Le bouton en forme de dossier en ajoute un, avec ses sous-dossiers. Les mêmes sons se retrouvent dans tous
les projets, et un fichier ajouté au dossier apparaît à la prochaine ouverture de l'onglet.

- **Écouter** : cliquer sur un son. Cliquer sur sa forme l'arrête ou le relance. D'un long fichier, les
  trois premières minutes s'écoutent.
- **Poser** : glisser le son sur la timeline, ou « Ajouter à la tête de lecture ». Avec Ctrl ou Maj, en
  choisir plusieurs : ils se posent l'un après l'autre.
- **Trouver** : la recherche regarde les noms des fichiers et de leurs dossiers.

Un clic droit retire un dossier de l'onglet. Rien n'est copié, déplacé ni supprimé : un projet a besoin
que les sons posés restent à leur place.

### Console de mixage

Maj + C ouvre la console à côté de la timeline : une tranche par piste son, et celle de la sortie. Chaque
tranche a son volume, sa balance, son vumètre et ses propres effets, appliqués après ceux des clips.
**M** coupe la piste, **S** n'écoute qu'elle, et l'export suit ces choix. Un double-clic sur un curseur le
rétablit, sur un nom le change.

Sous la sortie, le volume perçu des trois dernières secondes, en LUFS. Pendant la lecture, le spectre du son
s'affiche derrière la courbe d'un égaliseur ouvert : celui de la piste, ou de la sortie.

### Surround 5.1 et 7.1

Le choix « Son » de l'onglet Projet passe le montage en 5.1 ou en 7.1. Rien ne change tant qu'aucun son
n'est déplacé : la stéréo reste dans les deux enceintes avant.

Dans la page Son d'un clip, « Autour de l'auditeur » montre la salle vue de dessus. Glisser le point place
le son : sur le cercle il vient d'une direction, au centre il vient de partout. Il s'arrête sur les
enceintes proches, sauf avec Maj. Dessous, tout s'anime avec des images clés :

- **Direction** et **Éloignement** : la place du point
- **Ouverture** : l'écart entre la gauche et la droite du son. À zéro, tout sort d'un seul point : devant,
  une voix passe ainsi dans l'enceinte centrale, comme au cinéma
- **Voie centrale** : à zéro, un son de face sort des deux enceintes avant plutôt que de celle du milieu
- **Caisson** : graves du son envoyés au caisson de basses

Le bouton en forme d'orbite fait bouger le son du début à la fin du clip : un tour, une traversée. Dans la
console, chaque piste se place de la même façon, et les vumètres montrent toutes les voies. Une
réverbération posée sur un clip répond de tout autour de l'auditeur.

« Écoute », dans l'onglet Projet, choisit entre les enceintes, le casque et la stéréo. Au casque, chaque
enceinte s'entend d'où elle serait dans la pièce. Cliquer sur une enceinte du dessin la fait entendre seule,
pour vérifier les branchements. Ce choix reste sur ce PC et ne change pas l'export.

Un fichier déjà en 5.1 ou en 7.1 garde ses voies dans un montage surround. À l'export, « Son » choisit les
voies. MP4, MOV, MKV, WebM, WAV, FLAC et Opus vont jusqu'au 7.1, AC-3, E-AC-3, ALAC et AIFF jusqu'au 5.1,
et les autres, dont le MP3, sont ramenés en stéréo.

Pour une télévision reliée à un home cinéma, prendre « MP4 H.264, son Dolby pour home cinéma » : beaucoup
de télévisions ne transmettent en 5.1 que le Dolby.

### Enregistrer une voix

Maj + R ouvre l'enregistrement. Le montage défile à partir de la tête de lecture, et la voix se pose sur
la piste « Voix », calée sur ce qui s'entendait. Espace arrête. Avec des enceintes, décocher « Entendre le
montage », sinon le micro l'enregistre aussi.

Les fichiers vont dans un dossier « Enregistrements », à côté du projet s'il est déjà enregistré, sinon
dans le dossier de données de l'application. Ils s'écrivent au fur et à mesure : une panne ne fait pas
perdre ce qui est déjà dit.

### Rythme

**B** repère les temps d'une musique, ou les sons qui claquent : tirs, coups, impacts. La timeline les
montre, puis un bouton y pose des repères, coupe les plans ou donne des à-coups de zoom. « Un sur 4 » garde
le début des mesures, et « Décaler d'un temps » corrige si ce n'est pas le bon. Sur une musique très rapide
ou très lente, le tempo trouvé peut être la moitié ou le double du vrai : « Un sur 2 » ou « Deux par temps »
le rattrape.

**Maj + B** fait suivre à un réglage la force d'un son, ou de ses graves, médiums ou aigus : taille,
exposition, tremblement, lueur… Le mouvement devient des images clés, qui se retouchent ensuite.

## Vitesse d'export

La carte graphique compose les images et les prépare pour l'encodeur, quel que soit le format.
Une carte NVIDIA encode aussi la vidéo, en H.264 jusqu'à 4096 pixels de côté, en H.265 et en AV1
jusqu'à 8192 (AV1 : à partir des RTX 40). C'est une limite de la puce. Au-delà, le processeur prend
le relais, avec un réglage plus rapide pour les très grandes images. Sous Windows, une carte AMD ou Intel
encode le H.264 et le H.265 par le système.

L'installateur Windows ne contient ni x264, ni x265, ni VP8, ni VP9. Sans carte graphique compatible, le
H.264 passe alors par OpenH264, qui fait des fichiers environ deux fois plus lourds. Les paramètres, page
Export, téléchargent ces encodeurs d'un clic (39 Mo) : FFmpeg, un programme indépendant sous licence GPL.
Le MP4 AV1 s'en passe et donne les fichiers les plus légers.

La fenêtre d'export annonce la durée et dit lequel des deux encode. Cette durée s'ajuste aux exports
déjà faits sur le même PC.

## Exporter sans interface

```sh
simplecut formats
simplecut render projet.scut film.mp4 --format mp4-h265 --size 2160 --fps 60 --quality high --loudness -14
simplecut convert *.mkv --format mp4-h264 --to sortie
```

## Assistant

L'onglet Assistant monte à partir d'une demande écrite, par exemple « enlève les silences du premier
clip ». Il travaille avec Claude (clé API, chaque demande est payante) ou avec un modèle local servi
par [Ollama](https://ollama.com/download), au choix dans ses réglages. Ctrl + Z annule toute une
demande.

L'assistant n'exécute pas de code et ne touche pas aux fichiers : il dispose d'une liste fermée de
gestes de montage. Il ne voit pas les images et n'entend pas le son. Avec Claude, la demande, les noms
des médias et des effets enregistrés, la description du montage et les transcriptions utiles sont envoyés à
Anthropic.

## Scripts

Ctrl + P ouvre un éditeur avec des exemples et la référence complète. Un script s'annule en un seul
Ctrl + Z, et s'il échoue le montage ne change pas.

```python
rush = project.add("interview.mp4")
clip = timeline.add(rush[10:95])  # de 10 s à 95 s
clip.remove_silences(level=-40, shortest=0.6)

for plan in timeline.video[0].clips[::2]:
    plan.animate("scale", 1.0, 1.08)

ralenti = timeline.add(rush[95:97])
ralenti.speed = 0.25
ralenti.fill_slow_motion()  # images intermédiaires

timeline.title("Bonjour", start=1, duration=3)
project.export("vlog.mp4", size=1080)
```

Un effet enregistré se pose et se règle par son nom :

```python
for plan in timeline.video[0].clips:
    plan = plan.apply_effect("Pulsation", Lueur=0.8)
print(plan.effect_settings)
```

Le son se règle de la même façon :

```python
clip.add_sound("echo", time=0.3, feedback=0.5).animate("mix", 0, 0.6)
clip.sound_chain("phone")
timeline.audio[0].volume = -4
timeline.output.add_sound("limiter")
timeline.mark(musique.beats(every=4))  # un repère par mesure
plan.react(musique, "scale", 1.12, band="low")  # l'image bat avec les basses
```

Sans interface : `simplecut run script.py projet.scut --save resultat.scut`

Un script a les mêmes droits que tout programme Python lancé sur le PC : n'exécuter que des scripts
de confiance. Un projet ne contient jamais de script, donc en ouvrir un n'exécute rien.

## Confier les calculs à un autre PC

Les exports, les conversions, les transcriptions, les détourages, les images intermédiaires, le suivi de mouvement, les proxies
et les formes d'onde des longs rushs peuvent se faire sur un autre PC, par exemple celui qui a la
meilleure carte graphique. Il faut la même version de SimpleCut des deux côtés.

1. Sur le PC qui calcule, ouvrir « Serveurs » (Ctrl + Maj + J), cocher « Prêter ce PC aux autres »
   puis « Afficher un code ». Windows demande alors d'autoriser Python sur le réseau privé.
2. Sur l'autre, ouvrir la même fenêtre, y taper l'adresse et le code, puis « Ajouter ». Le serveur
   reste dans la liste, avec son état : un clic suffit ensuite pour s'en servir. Si son adresse
   change, taper la nouvelle sans code.
3. Le choix « Calculer sur » apparaît dans les fenêtres d'export, de conversion, de sous-titres et
   dans l'outil de détourage.

Tout est à la charge du serveur au départ. Sur le PC prêté, « Répartition des tâches… » laisse au
client celles que l'on veut, avec un conseil pour chacune ; `simplecut serve --duty proxy=client`
fait de même sans écran.

- Dès qu'un serveur est choisi, les rushs du montage y partent en arrière-plan. Les originaux
  restent des deux côtés, et le projet sur le client : perdre le serveur ne fait rien perdre.
- Si le serveur ne répond plus, un suivi, un proxy ou une forme d'onde se refait seul sur le client.
  Un export attend son retour, ou reprend sur ce PC depuis la file d'attente.
- L'aperçu, la lecture et les vignettes se calculent encore sur le client.

Sur une machine sans écran, `simplecut serve` affiche l'adresse et le code, et `simplecut serve
--help` donne les réglages : port, dossier, place réservée aux médias, PC acceptés.

- Seuls les fichiers utiles partent, et une seule fois : le serveur les reconnaît à leur contenu.
  Pour une transcription, seul le son part.
- Une coupure n'arrête rien : l'envoi reprend où il en était, et le calcul continue quatre heures
  sans nouvelles.
- Aucun des deux PC ne se met en veille tout seul pendant un envoi ou un calcul.
- Avant l'envoi, ce PC lit les fichiers en entier pour les reconnaître. Rien ne passe encore sur le
  réseau, et cela peut durer plusieurs minutes pour des centaines de Go.
- Le serveur garde 100 Go de médias, pour ne pas les redemander. Un montage plus gros dépasse cette
  place tant que son disque le permet.
- Le code ne sert qu'une fois. Ensuite, chaque PC a son certificat, et tout est chiffré (TLS 1.3).
- Un serveur ne fait que ces tâches, jamais de script, et ne lit que les fichiers reçus. Il lit
  pourtant les médias qu'on lui envoie : n'accepter que des PC de confiance.
- Il n'écoute que le réseau local et les VPN. Pour s'en servir d'ailleurs, passer par un VPN comme
  WireGuard ou Tailscale plutôt que d'ouvrir un port de la box.

## Monter à plusieurs

« Montage à plusieurs » (Ctrl + Maj + M) partage le montage ouvert sur un serveur, ou rejoint celui
d'un autre. Le serveur peut être ce PC, s'il est prêté dans la fenêtre « Serveurs ».

- Chaque action apparaît aussitôt chez soi, puis chez les autres. Leurs têtes de lecture se voient
  sur la timeline, avec leurs noms.
- Annuler ne retire que ses propres actions. Une action qui vise un clip supprimé entre-temps par
  quelqu'un d'autre reste sans effet.
- Chacun a sa sélection, sa tête de lecture et sa séquence ouverte.
- Les médias, les LUT et les masques passent d'un PC à l'autre par le serveur, à l'arrière-plan. Un
  gros rush met le temps que permet la connexion ; on peut monter en attendant. Les polices
  ajoutées, elles, ne sont pas envoyées.
- Une coupure n'empêche pas de continuer : tout se met d'accord au retour de la connexion.
- En quittant, on garde une copie du montage, à enregistrer comme un projet ordinaire. Le montage
  partagé reste sur le serveur jusqu'à ce que le PC qui l'a partagé le retire.
- Le résultat d'un script ou de l'assistant n'est pas appliqué si quelqu'un a modifié le montage
  pendant son exécution : le relancer.

## Raccourcis

Ce sont ceux d'origine. Tous se changent dans les paramètres (F1), sauf les gestes à la souris.

### Projet et fenêtres

| Touche | Action |
| --- | --- |
| Ctrl + N, Ctrl + O | Nouveau projet, ouvrir un projet |
| Ctrl + S, Ctrl + Maj + S | Enregistrer, enregistrer sous |
| Ctrl + I, Ctrl + E | Importer, exporter |
| Ctrl + Maj + O | Accueil |
| Ctrl + Maj + E | Convertir des fichiers |
| Ctrl + J | File d'attente |
| Ctrl + P | Scripts Python |
| Ctrl + Maj + J | Serveurs |
| Ctrl + Maj + M | Montage à plusieurs |
| F1 | Paramètres |

### Lecture et déplacement

| Touche | Action |
| --- | --- |
| Espace | Lecture ou pause |
| Gauche, Droite | Image précédente, suivante |
| Maj + Gauche, Maj + Droite | Une seconde en arrière, en avant |
| Haut, Bas | Coupe ou repère précédent, suivant |
| Ctrl + Gauche, Ctrl + Droite | Image clé précédente, suivante |
| Début, Fin | Aller au début, à la fin |
| F | Aperçu en plein écran |
| Ctrl + molette, Ctrl + + et Ctrl + - | Zoomer dans la timeline |
| Maj + Z | Voir toute la timeline |

### Couper et assembler

| Touche | Action |
| --- | --- |
| S | Couper à la tête de lecture |
| Maj + S | Couper toutes les pistes |
| Q | Couper et supprimer ce qui est à gauche de la tête, dans le clip |
| D | Couper et supprimer ce qui est à droite de la tête, dans le clip |
| Suppr | Supprimer (la suite se recale si le recalage est actif) |
| Maj + Suppr | Supprimer avec le comportement inverse |
| G | Combler le trou sous la tête de lecture |
| R | Activer ou non le recalage automatique |
| N | Activer ou non l'aimantation |
| L | Lier ou délier l'image et le son |
| A | Ancrer ou libérer |
| Maj + A | Activer ou non l'ancrage automatique |
| M | Poser ou retirer un repère |
| Ctrl + G | Imbriquer la sélection dans une séquence |
| Retour arrière | Revenir au montage principal |
| Ctrl + K | Couper les silences |

### Choisir, copier, annuler

| Touche | Action |
| --- | --- |
| Ctrl + clic, Maj + clic | Ajouter à la sélection, ou en retirer |
| Alt + clic | Prendre seulement l'image ou le son |
| Ctrl + A | Tout sélectionner |
| Ctrl + Maj + A | Sélectionner tout ce qui suit la tête de lecture |
| Ctrl + C, Ctrl + X, Ctrl + V | Copier, couper, coller à la tête de lecture |
| Ctrl + Maj + V | Coller seulement les réglages, fondus et images clés |
| Ctrl + Alt + V | Coller seulement l'étalonnage |
| Ctrl + D | Dupliquer |
| Ctrl + Z, Ctrl + Y | Annuler, rétablir |

### Titres, image et son

| Touche | Action |
| --- | --- |
| T | Ajouter un titre |
| X | Dernière transition utilisée, sur la coupe la plus proche (clic droit sur le bouton : choisir) |
| K | Poser ou retirer une image clé (placement, volume, ou réglages déjà animés) |
| Ctrl + T | Sous-titres automatiques |
| Maj + N | Ouvrir ou fermer l'éditeur de nœuds |
| Maj + C | Ouvrir ou fermer la console de mixage |
| Maj + R | Enregistrer une voix |
| B | Caler sur le rythme |
| Maj + B | Animer d'après le son |

## Mises à jour

Au lancement, SimpleCut demande à GitHub le numéro de la dernière version, sans rien envoyer d'autre.
S'il y en a une nouvelle, un bouton apparaît en haut de la fenêtre : il la télécharge, vérifie son
empreinte, l'installe et rouvre SimpleCut. Les projets, les réglages et les modules téléchargés
restent. La recherche au lancement se coupe dans « Mises à jour », en bas de l'accueil.

Un dossier suivi par git n'est jamais modifié : la nouvelle version y est seulement annoncée. Les PC
qui montent ensemble ou partagent leurs calculs doivent avoir la même version.
