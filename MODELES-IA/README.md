# Modèles d'intelligence artificielle utilisés par FamilyGuard AI

Le code source attend exactement ces deux fichiers dans le même dossier que `camera_client.py` :

- `face_detection_yunet_2023mar.onnx` — détecteur YuNet (environ 233 Ko).
- `face_recognition_sface_2021dec.onnx` — reconnaisseur SFace (environ 38,7 Mo).

## Téléchargement automatique (recommandé)

Depuis la racine du projet :

```bash
# Télécharger les modèles pour la version 1
python scripts/telecharger_modeles.py --version v1

# Télécharger les modèles pour la version 2
python scripts/telecharger_modeles.py --version v2

# Télécharger une copie pour chacune des deux versions
python scripts/telecharger_modeles.py --version both
```

Le script télécharge les modèles depuis le dépôt officiel OpenCV Zoo hébergé sur Hugging Face et vérifie leurs empreintes SHA-256. Il conserve les fichiers déjà téléchargés lorsque leur empreinte est correcte.

## Téléchargement manuel

Depuis le dossier du Raspberry Pi de la version choisie :

```bash
curl -L --fail -o face_detection_yunet_2023mar.onnx \
  https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

curl -L --fail -o face_recognition_sface_2021dec.onnx \
  https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

## Empreintes SHA-256 attendues

| Fichier | SHA-256 |
|---|---|
| YuNet | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| SFace | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` |

Sous Linux, vérifiez avec :

```bash
sha256sum face_detection_yunet_2023mar.onnx face_recognition_sface_2021dec.onnx
```

Sous Windows PowerShell :

```powershell
Get-FileHash .\face_detection_yunet_2023mar.onnx -Algorithm SHA256
Get-FileHash .\face_recognition_sface_2021dec.onnx -Algorithm SHA256
```

## Licences et attribution

- YuNet : le README du modèle OpenCV Zoo indique la licence MIT.
- SFace : le README du modèle OpenCV Zoo indique la licence Apache 2.0.

Consultez les notices originales avant toute redistribution ou utilisation commerciale :
- https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface

Les fichiers de poids ONNX ne sont pas intégrés à cette archive : l'environnement de préparation ne permet pas de récupérer les binaires externes. Le script ci-dessus les télécharge directement depuis les sources indiquées et contrôle leur intégrité. Ne remplacez pas les modèles par des fichiers vides ou des fichiers HTML enregistrés avec l'extension `.onnx`.
