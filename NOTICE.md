# SimpleCut

Copyright © 2026 Gaëtan Lecolloëc (g70333)

SimpleCut est gratuit et son code est public. Il est sous licence Apache 2.0, avec la condition
« Commons Clause ». Leur texte, dans le fichier `LICENSE`, fait foi. Il est distribué sans aucune
garantie.

En bref, et sans remplacer la licence :

- chacun peut utiliser SimpleCut, l'étudier, le modifier et le distribuer gratuitement ;
- toute copie, modifiée ou non, garde ce fichier et le nom de l'auteur, « SimpleCut, par Gaëtan
  Lecolloëc (g70333) », et une version modifiée dit qu'elle l'est ;
- personne ne peut vendre SimpleCut, ni un produit ou un service payant dont la valeur vient
  essentiellement de lui.

Les vidéos, les images et les sons faits avec SimpleCut ne sont pas concernés : ils appartiennent à ceux
qui les font, qui peuvent les vendre ou les monétiser.

## Ce qui vient d'autres auteurs

La condition « Commons Clause » ne porte pas sur ces éléments.

- Les polices de `simplecut/fonts` gardent leur propre licence, jointe à chacune.
- Les bibliothèques installées avec SimpleCut gardent chacune la leur :

| Bibliothèque | Licence |
|---|---|
| PySide6 (Qt) | LGPL v3 |
| PyAV | BSD |
| FFmpeg, livré par l'installateur Windows | LGPL v3, sans x264 ni x265 |
| OpenH264, SVT-AV1, dav1d, libaom | BSD |
| NumPy | BSD |
| ModernGL, sounddevice | MIT |
| Pillow | MIT-CMU |
| pillow-heif | BSD, avec libheif et libde265 sous LGPL v3 |
| cryptography | Apache 2.0 ou BSD |
| Python, livré par l'installateur Windows | Python Software Foundation License |

- L'installateur Windows range dans le dossier `licences` la liste complète des bibliothèques vidéo et
  photo, leur licence et l'adresse de leur code source. Celles sous LGPL sont des fichiers séparés, que
  chacun peut remplacer par sa propre version. Le code source de Qt et de PySide6 est sur
  [code.qt.io](https://code.qt.io).
- Sans l'installateur, `pip` télécharge PyAV et pillow-heif depuis PyPI. Ces versions-là contiennent
  x264 et x265, sous GPL v2 ou ultérieure. SimpleCut ne les distribue pas.
- Ce que l'application télécharge à la demande ne fait pas partie de SimpleCut : le programme FFmpeg de
  imageio-ffmpeg, avec x264 et x265 (GPL v3), faster-whisper et onnxruntime (MIT), les modèles IS-Net
  (Apache 2.0) et BiRefNet (MIT), le modèle BlazePose de MediaPipe (Apache 2.0), le modèle RIFE 4.25 de Practical-RIFE (MIT, converti par webtween, MIT), le module d'Anthropic (Apache 2.0), et les bibliothèques CUDA de NVIDIA,
  qui ne sont pas libres.
