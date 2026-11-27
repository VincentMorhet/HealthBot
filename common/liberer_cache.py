"""Libère le cache de pages des fichiers de poids déjà chargés par vLLM (2026-11-13).

Sur le GB10 (mémoire unifiée), le cache de pages n'est pas vu comme libre par CUDA : après le chargement d'un
modèle de 67 Go, le client d'évaluation ne pouvait plus créer de contexte CUDA pour le reclasseur. Sans droits
root, posix_fadvise(DONTNEED) sur chaque fichier suffit à rendre ces pages (propres) au système.
Usage : python -m common.liberer_cache <dossier ou fichier>...
"""
import os
import sys


def liberer(chemin: str) -> int:
    n = 0
    for racine, _, fichiers in os.walk(chemin) if os.path.isdir(chemin) else [("", None, [chemin])]:
        for f in fichiers:
            p = os.path.realpath(os.path.join(racine, f))
            try:
                fd = os.open(p, os.O_RDONLY)
            except OSError:
                continue
            try:
                n += os.fstat(fd).st_size
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
    return n


if __name__ == "__main__":
    total = sum(liberer(c) for c in sys.argv[1:])
    print(f"cache libéré pour {total / 1e9:.1f} Go de fichiers")
