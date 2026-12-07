#!/usr/bin/env python3
"""
Télécharge les modèles ONNX YuNet et SFace utilisés par FamilyGuard AI.
Les fichiers sont placés directement à côté de camera_client.py.
Les empreintes SHA-256 sont vérifiées avant de conserver chaque fichier.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS = {
    "face_detection_yunet_2023mar.onnx": {
        "url": "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "size_label": "environ 233 Ko",
    },
    "face_recognition_sface_2021dec.onnx": {
        "url": "https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "size_label": "environ 38,7 Mo",
    },
}

DESTINATIONS = {
    "v1": ROOT / "Version-1-Sans-Firebase" / "PI",
    "v2": ROOT / "Version-2-Avec-Firebase" / "RaspberryPi",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "FamilyGuard-AI-model-installer/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            total = response.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            received = 0
            with temporary.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    received += len(chunk)
                    if total_bytes:
                        percent = received * 100 / total_bytes
                        print(
                            f"\r  Téléchargement : {percent:5.1f}% "
                            f"({received:,}/{total_bytes:,} octets)",
                            end="",
                            flush=True,
                        )
                    else:
                        print(
                            f"\r  Reçu : {received:,} octets",
                            end="",
                            flush=True,
                        )
        print()
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def ensure_model(folder: Path, filename: str, info: dict) -> None:
    destination = folder / filename
    expected = info["sha256"]

    if destination.exists():
        actual = sha256(destination)
        if actual == expected:
            print(f"  Déjà présent et vérifié : {filename}")
            return
        print(f"  Fichier existant invalide : {filename} — nouveau téléchargement.")

    print(f"  Téléchargement de {filename} ({info['size_label']})")
    download(info["url"], destination)

    actual = sha256(destination)
    if actual != expected:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"Empreinte SHA-256 incorrecte pour {filename}. "
            "Le fichier téléchargé a été supprimé."
        )
    print(f"  OK — empreinte SHA-256 vérifiée : {filename}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Télécharger les modèles YuNet et SFace de FamilyGuard AI."
    )
    parser.add_argument(
        "--version",
        choices=("v1", "v2", "both"),
        default="both",
        help="Version cible : v1, v2 ou both (les deux). Par défaut : both.",
    )
    args = parser.parse_args()

    versions = ("v1", "v2") if args.version == "both" else (args.version,)
    print("FamilyGuard AI — installation des modèles ONNX")
    print("Source : dépôt officiel OpenCV Zoo hébergé sur Hugging Face")
    print("Une connexion Internet est nécessaire.\n")

    try:
        for version in versions:
            folder = DESTINATIONS[version]
            folder.mkdir(parents=True, exist_ok=True)
            print(f"[{version.upper()}] Dossier : {folder}")
            for filename, info in MODELS.items():
                ensure_model(folder, filename, info)
            print()
    except Exception as exc:
        print(f"\nERREUR : {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "Vérifiez la connexion Internet puis relancez la même commande. "
            "Les fichiers déjà téléchargés et vérifiés seront conservés.",
            file=sys.stderr,
        )
        return 1

    print("Terminé. Les deux modèles sont prêts pour la version sélectionnée.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
