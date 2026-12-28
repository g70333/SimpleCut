"""Serveur de calcul : les tâches lourdes d'un PC, faites par un autre.

`host` écoute, `link` s'y connecte, `relay` fait passer une tâche entière. Les deux côtés se
reconnaissent par des certificats donnés à l'appairage : voir `identity`.
"""

PORT = 7420
