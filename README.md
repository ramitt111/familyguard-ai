# FamilyGuard AI — Documentation complète (français)

FamilyGuard AI est un prototype de détection et de reconnaissance faciales reposant sur un **Raspberry Pi**, une caméra et un tableau de bord web exécuté sur un PC. Le Raspberry Pi capture les images et réalise localement l'inférence IA. Le PC héberge l'API FastAPI, le tableau de bord et la base de données SQLite.

Cette archive rassemble deux variantes du projet :

- **Version 1 — Sans Firebase :** communication directe entre le Raspberry Pi et le PC sur le réseau local.
- **Version 2 — Avec Firebase :** synchronisation entre le Raspberry Pi et le PC au moyen de Firebase Realtime Database.

> **Avertissement :** la reconnaissance faciale est probabiliste et peut se tromper. Ce prototype ne doit pas être utilisé comme unique moyen de contrôle d'accès, de réponse aux urgences ou de prise de décision critique pour la sécurité.

## Captures d'écran du tableau de bord

Les captures ci-dessous illustrent l'interface avec des noms et événements de démonstration ainsi qu'une image de caméra synthétique. Elles ne représentent pas des captures réelles de personnes filmées.

### Vue d'ensemble

![Vue d'ensemble du tableau de bord FamilyGuard AI](docs/captures/01-vue-ensemble.png)

### Profils enregistrés

![Écran des profils enregistrés](docs/captures/02-profils-enregistres.png)

### Historique des activités

![Historique des activités](docs/captures/03-historique-activite.png)

### Alertes et règles hebdomadaires

![Alertes et règles hebdomadaires](docs/captures/04-alertes-et-regles-hebdomadaires.png)

## 1. Choisir la version à installer

| Critère | Version 1 — Sans Firebase | Version 2 — Avec Firebase |
|---|---|---|
| Communication Pi-PC | Requêtes HTTP directes sur le réseau local | Firebase Realtime Database via HTTPS |
| Réseau nécessaire | Le Pi et le PC doivent être joignables sur le même réseau local | Les appareils peuvent être sur des réseaux différents ; accès Internet requis |
| Synchronisation des profils | Le Pi télécharge les profils depuis le point d'accès `/profiles` du PC | Le PC publie les profils sur Firebase ; le Pi récupère les révisions mises à jour |
| Résultats de reconnaissance | Le Pi envoie les résultats et l'image JPEG au point d'accès `/detect` du PC | Le Pi envoie les résultats et des instantanés JPEG périodiques à Firebase |
| Dépendances supplémentaires | Aucune plateforme cloud | Firebase Authentication et Realtime Database |
| Complexité de configuration | Plus faible | Plus élevée : comptes et règles Firebase à configurer |

### Architecture de la version 1

![Architecture de la version 1 sans Firebase](docs/captures/architecture-v1-sans-firebase.png)

Le Raspberry Pi récupère les profils enregistrés sur le PC et lui transmet directement les résultats de reconnaissance. Le tableau de bord et la base SQLite restent hébergés localement sur le PC.

### Architecture de la version 2

![Architecture de la version 2 avec Firebase](docs/captures/architecture-v2-avec-firebase.png)

Le Raspberry Pi et le PC échangent leurs données par l'intermédiaire de Firebase. Le PC continue d'exécuter le serveur FastAPI et d'héberger le tableau de bord : **Firebase n'héberge pas le tableau de bord**.

### Quelle version choisir ?

- Choisissez la **version 1** si le Raspberry Pi et le PC resteront sur le même réseau privé et si vous souhaitez une installation plus simple.
- Choisissez la **version 2** si les deux appareils peuvent se trouver sur des réseaux différents et si vous êtes à l'aise avec la configuration de Firebase Authentication et des règles de la base de données.

Ne mélangez pas les fichiers des deux versions. Suivez l'arborescence et les instructions d'une seule version à la fois.

## 2. Fonctionnement général

1. **Capture vidéo :** `Picamera2` récupère les images de la caméra connectée au Raspberry Pi.
2. **Détection des visages :** OpenCV et le modèle YuNet localisent les visages dans les images.
3. **Reconnaissance faciale :** le modèle SFace d'OpenCV extrait les caractéristiques faciales et les compare aux profils enregistrés.
4. **Synchronisation :** le Pi transmet les résultats au PC directement (version 1) ou par Firebase (version 2).
5. **Tableau de bord et stockage :** le PC sert l'interface web avec FastAPI et conserve les profils, l'historique et les règles dans `familyguard_faces.sqlite3`.

Le tableau de bord comprend notamment :

- L'état de connexion de la caméra et la dernière image reçue.
- Le nombre de visages détectés et de personnes reconnues.
- La liste des profils enregistrés et le nombre d'échantillons associés.
- L'historique récent des événements et l'export CSV.
- Les alertes relatives aux visages inconnus et aux règles horaires.
- Des règles hebdomadaires indiquant les lieux et plages horaires attendus.
- Des annonces vocales facultatives dans le navigateur et un thème clair/sombre.

Une règle hebdomadaire est une **alerte contextuelle**, pas une fonction de géolocalisation. Par exemple, si une personne est censée être à l'université et que la caméra du domicile la reconnaît pendant cette plage horaire, l'application peut enregistrer un événement lié à cette règle. Le code attend trois reconnaissances consécutives et limite l'alerte à une occurrence par règle et par jour. Cela ne prouve ni la localisation d'une personne ni sa présence réelle dans le lieu attendu.

## 3. Contenu de l'archive

```text
FamilyGuard-AI-Complet-FR/
  README.md
  CONTENU-DE-L-ARCHIVE.txt
  docs/
    captures/
      01-vue-ensemble.png
      02-profils-enregistres.png
      03-historique-activite.png
      04-alertes-et-regles-hebdomadaires.png
      architecture-v1-sans-firebase.png
      architecture-v2-avec-firebase.png
  scripts/
    telecharger_modeles.py
  MODELES-IA/
    README.md
  Presentation/
    Presentation-FamilyGuard-AI-V5.pdf
    LISEZ-MOI.txt
  Version-1-Sans-Firebase/
    PC/
      dashboard.html
      familyguard_faces.sqlite3
      requirements.txt
      server.py
    PI/
      camera_client.py
      face_detection_yunet_2023mar.onnx       # à télécharger séparément
      face_recognition_sface_2021dec.onnx     # à télécharger séparément
  Version-2-Avec-Firebase/
    Firebase/
      database_rules.json
    PC/
      dashboard.html
      familyguard_faces.sqlite3
      firebase_config.json
      firebase_transport.py
      requirements.txt
      server.py
      server - Copie.py                       # copie supplémentaire ; lancer server.py
    RaspberryPi/
      camera_client.py
      firebase_config.json
      firebase_transport.py
      pi_cloud.py
      requirements-firebase.txt
      face_detection_yunet_2023mar.onnx       # à télécharger séparément
      face_recognition_sface_2021dec.onnx     # à télécharger séparément
```

Les deux modèles ONNX ne sont **pas physiquement intégrés** dans cette archive. Le dossier `scripts/` contient un installateur qui les télécharge depuis les sources officielles et vérifie leurs empreintes SHA-256. Le dossier `MODELES-IA/` contient les liens, tailles, empreintes et informations de licence. Le client Raspberry Pi attend les deux fichiers dans le même dossier que `camera_client.py`.

Les bases SQLite fournies dans les deux versions sont conservées. Chacune contient déjà un profil enregistré : il s'agit de données biométriques à traiter comme sensibles. Vérifiez que vous êtes autorisé à utiliser ce profil avant tout démarrage ou partage de l'archive. Le serveur PC utilise le fichier `familyguard_faces.sqlite3` situé dans le même dossier que `server.py`. Le serveur crée automatiquement les tables manquantes, mais la base fournie peut déjà contenir des profils. Faites une sauvegarde avant toute modification et ne remplacez pas la base si vous devez conserver les profils existants.

**Sécurité des identifiants :** le fichier de configuration Firebase du PC dans la version 2 a été remplacé dans cette archive par un modèle contenant des valeurs fictives. Vous devez le compléter avec les informations de votre propre projet Firebase. Le fichier de configuration du Pi contient également des valeurs à remplacer. Ne publiez jamais ces fichiers avec de vrais identifiants.

La présentation PDF fournie est intitulée **FamilyGuard AI V5**. Elle est incluse comme support de présentation conceptuelle. Les dossiers de code fournis dans cette archive correspondent aux versions 1 et 2 ; la présentation V5 ne signifie pas que toutes les fonctions illustrées sont présentes dans ces deux versions du code.

## 4. Prérequis et modèles IA

### Côté PC

- Windows 10/11 ou une distribution Linux récente.
- Python **3.10 ou supérieur**.
- Pour la version 1 : accès réseau local au Raspberry Pi.
- Pour la version 2 : accès Internet aux services Firebase.

### Côté Raspberry Pi

- Raspberry Pi OS Bullseye ou version ultérieure.
- Une caméra Raspberry Pi compatible et fonctionnelle avec Picamera2.
- Python 3.
- Accès au réseau local pour la version 1 ou accès Internet pour la version 2.
- En option : un écran LCD 16×2 avec interface I²C et adaptateur PCF8574 à l'adresse `0x27`. Le programme caméra peut fonctionner sans cet écran.

### Télécharger et installer automatiquement les modèles YuNet et SFace

Le code utilise deux modèles précis :

| Fichier | Rôle | Taille approximative |
|---|---|---:|
| `face_detection_yunet_2023mar.onnx` | Détecter les visages dans l'image | 233 Ko |
| `face_recognition_sface_2021dec.onnx` | Extraire et comparer les caractéristiques faciales | 38,7 Mo |

Depuis la **racine du projet** (le dossier qui contient `README.md`), exécutez une seule commande selon la version choisie :

```bash
# Modèles de la version 1
python scripts/telecharger_modeles.py --version v1

# Modèles de la version 2
python scripts/telecharger_modeles.py --version v2

# Modèles des deux versions
python scripts/telecharger_modeles.py --version both
```

Sous Windows, vous pouvez remplacer `python` par `py` :

```powershell
py .\scripts\telecharger_modeles.py --version v1
```

Le script place les fichiers automatiquement aux bons endroits :

- Version 1 : `Version-1-Sans-Firebase/PI/`
- Version 2 : `Version-2-Avec-Firebase/RaspberryPi/`

Il vérifie les empreintes SHA-256 après téléchargement et supprime un fichier dont l'empreinte ne correspond pas. Une connexion Internet est nécessaire. Vous pouvez exécuter le script sur le PC avant de copier le dossier Pi sur le Raspberry Pi, ou directement sur le Pi si vous y avez copié l'archive complète.

**Téléchargement manuel**, si vous avez copié uniquement le dossier Pi sur le Raspberry Pi : placez-vous dans ce dossier et exécutez :

```bash
curl -L --fail -o face_detection_yunet_2023mar.onnx \
  https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

curl -L --fail -o face_recognition_sface_2021dec.onnx \
  https://huggingface.co/opencv/opencv_zoo/resolve/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

Empreintes SHA-256 attendues :

- YuNet : `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- SFace : `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`

Les modèles YuNet et SFace proviennent d'OpenCV Zoo. La fiche YuNet indique la licence MIT ; la fiche SFace indique la licence Apache 2.0. Consultez les notices d'origine avant redistribution ou utilisation commerciale : [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) et [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface).


## 5. Installer et démarrer le serveur PC

Cette procédure s'applique aux deux versions. Ouvrez un terminal dans le dossier `PC` de la version choisie.

### Windows — PowerShell

Pour la version 1 :

```powershell
cd .\Version-1-Sans-Firebase\PC
```

Pour la version 2, utilisez plutôt :

```powershell
cd .\Version-2-Avec-Firebase\PC
```

Créez ensuite un environnement virtuel et installez les dépendances :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si PowerShell bloque l'activation de l'environnement virtuel, ouvrez l'invite de commandes Windows et exécutez :

```bat
.venv\Scripts\activate.bat
```

Dans la version 2, `PC/requirements.txt` installe également `requests`, utilisé par le module de communication Firebase.

### Démarrer FastAPI

Depuis le dossier `PC`, avec l'environnement virtuel activé :

```powershell
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Dans la version 2, utilisez bien `server.py`, et non le fichier supplémentaire `server - Copie.py`.

Ouvrez le tableau de bord sur le PC :

```text
http://127.0.0.1:8000
```

Vérifiez l'état du serveur :

```text
http://127.0.0.1:8000/health
```

La réponse attendue est de la forme :

```json
{
  "status": "online",
  "service": "FamilyGuard AI"
}
```

Pour ouvrir le tableau de bord depuis un autre appareil du même réseau local, utilisez l'adresse IPv4 privée du PC :

```text
http://<ADRESSE_IP_LOCALE_DU_PC>:8000
```

Sous Windows, trouvez cette adresse avec `ipconfig`. Pour la version 1, il est préférable de réserver cette adresse dans le routeur ou de configurer une adresse locale stable afin que le Raspberry Pi puisse toujours joindre le PC.

Le serveur doit être lancé depuis le dossier `PC`, car il charge `dashboard.html` et `familyguard_faces.sqlite3` depuis ce répertoire.

## 6. Préparer le Raspberry Pi

La version 2 contient le fichier `requirements-firebase.txt`, qui installe notamment `requests`. La version 1 ne contient pas de fichier de dépendances dédié au Pi. Les deux clients caméra ont besoin de Picamera2, NumPy et OpenCV.

Installez Picamera2 depuis les paquets du système afin de conserver sa compatibilité avec les bibliothèques caméra et `libcamera` de Raspberry Pi OS :

```bash
sudo apt update
sudo apt full-upgrade -y

sudo apt install -y \
  python3-picamera2 \
  python3-venv \
  python3-pip \
  curl
```

Créez un environnement virtuel qui peut accéder à Picamera2 installé par le système :

Pour la version 1 :

```bash
cd ~/FamilyGuard/Version-1-Sans-Firebase/PI
```

Pour la version 2 :

```bash
cd ~/FamilyGuard/Version-2-Avec-Firebase/RaspberryPi
```

Créez et activez l'environnement :

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate

python -m pip install --upgrade pip
```

### Dépendances Python communes aux deux versions

Les deux clients Pi utilisent OpenCV, NumPy, Requests et Picamera2. Dans l'environnement virtuel activé :

```bash
python -m pip install --upgrade pip
python -m pip install "numpy<2" opencv-python==4.10.0.84 requests
```

Pour la version 2, installez également les dépendances déclarées par le projet :

```bash
python -m pip install -r requirements-firebase.txt
```

Ce fichier ajoute la dépendance Requests utilisée par le transport Firebase. L'installation précédente des bibliothèques communes reste nécessaire.

**Si le paquet OpenCV précompilé n'est pas disponible pour l'architecture de votre Pi :** installez OpenCV depuis Raspberry Pi OS avec `sudo apt install python3-opencv python3-numpy python3-requests`, recréez l'environnement avec `--system-site-packages`, puis vérifiez la présence de `FaceDetectorYN` et `FaceRecognizerSF`. N'installez pas simultanément plusieurs distributions concurrentes d'OpenCV dans le même environnement.

### Écran LCD facultatif

Si vous utilisez un écran LCD I²C :

```bash
python -m pip install RPLCD
```

Activez l'I²C avec `sudo raspi-config` → **Interface Options** → **I2C**, si votre écran en a besoin.

### Vérifier la version d'OpenCV

Le programme utilise les fonctions OpenCV `FaceDetectorYN` et `FaceRecognizerSF`. Vérifiez qu'elles sont disponibles :

```bash
python -c "import cv2; print(cv2.__version__); print('YuNet :', hasattr(cv2, 'FaceDetectorYN')); print('SFace :', hasattr(cv2, 'FaceRecognizerSF'))"
```

Les deux vérifications doivent afficher `True`. Si ce n'est pas le cas, vérifiez la version d'OpenCV installée dans l'environnement virtuel et installez une version compatible :

```bash
python -m pip install opencv-python==4.10.0.84
```

Conservez l'option `--system-site-packages` lors de la création de l'environnement virtuel afin que celui-ci puisse toujours accéder aux bibliothèques Picamera2 installées par le système.

## 7. Déployer la version 1 — connexion directe sur le réseau local

### Étape 1 — Démarrer le serveur PC

Suivez la section 5 et laissez le serveur Uvicorn en fonctionnement.

### Étape 2 — Trouver l'adresse IP du PC

Sous Windows :

```powershell
ipconfig
```

Repérez l'adresse IPv4 de la carte réseau connectée au même routeur que le Raspberry Pi.

### Étape 3 — Modifier l'adresse du serveur dans le Pi

Ouvrez le fichier :

```text
Version-1-Sans-Firebase/PI/camera_client.py
```

Au début du fichier, modifiez la variable `SERVER` pour indiquer l'adresse IP réelle du PC :

```python
SERVER = "http://<ADRESSE_IP_DU_PC>:8000"
```

N'ajoutez pas `/detect` à cette adresse : le programme ajoute lui-même les chemins des points d'accès.

### Étape 4 — Vérifier le pare-feu Windows

Autorisez les connexions entrantes TCP sur le port `8000` pour le profil réseau **Privé**, afin que le Raspberry Pi puisse joindre le PC.

Ne créez pas de redirection de port depuis Internet vers le port `8000`.

### Étape 5 — Démarrer le client caméra

Sur le Raspberry Pi, depuis le dossier `Version-1-Sans-Firebase/PI`, avec l'environnement virtuel activé :

```bash
python camera_client.py
```

Le client doit se connecter au PC, télécharger les profils existants, initialiser Picamera2 et commencer à transmettre les résultats de reconnaissance ainsi que les images.

### Échanges de la version 1

- Pi → PC : `POST /detect` pour envoyer l'image JPEG et les résultats déjà calculés.
- Pi ← PC : `GET /profiles` pour télécharger les profils faciaux.
- Tableau de bord : servi par le PC sur le port `8000`.

Le Raspberry Pi et le PC doivent pouvoir communiquer directement sur le réseau privé.

## 8. Déployer la version 2 — synchronisation Firebase

La version 2 utilise Firebase Authentication et Firebase Realtime Database. Le PC continue d'exécuter FastAPI localement ; Firebase sert de passerelle de synchronisation entre le PC et le Raspberry Pi.

### Étape 1 — Créer un projet Firebase

Dans la console Firebase :

1. Sélectionnez ou créez un projet Firebase.
2. Créez une base **Realtime Database** et notez son URL.
3. Dans Authentication → Sign-in method, activez la méthode **Email/Password**.
4. Créez deux comptes d'authentification distincts : un pour le PC et un pour le Raspberry Pi.
5. Copiez l'UID de chacun de ces comptes.

Utilisez deux comptes différents : les règles fournies distinguent les autorisations du PC de celles du Raspberry Pi.

Documentation officielle :

- [Configuration de Firebase Realtime Database](https://firebase.google.com/docs/database/rest/start)
- [Règles de sécurité liées à Firebase Authentication](https://firebase.google.com/docs/database/security/rules-conditions)

### Étape 2 — Configurer les règles de sécurité de la base

Ouvrez :

```text
Version-2-Avec-Firebase/Firebase/database_rules.json
```

Remplacez les valeurs fictives suivantes par les UID réels des comptes Firebase :

- `REPLACE_PC_UID` → UID du compte PC.
- `REPLACE_PI_UID` → UID du compte Raspberry Pi.

Collez ensuite le JSON modifié dans **Firebase Console → Realtime Database → Rules**, puis publiez les règles.

Les règles fournies prévoient les autorisations suivantes :

| Chemin dans la base | Lecture | Écriture |
|---|---|---|
| `familyguard/profiles` | PC et Raspberry Pi | PC uniquement |
| `familyguard/camera/latest` | PC uniquement | Raspberry Pi uniquement |
| `familyguard/camera/frame` | PC uniquement | Raspberry Pi uniquement |
| Tous les autres chemins | Refusée par défaut | Refusée par défaut |

Ne remplacez pas ces règles par des autorisations publiques de lecture et d'écriture.

### Étape 3 — Configurer le compte Firebase du PC

Modifiez :

```text
Version-2-Avec-Firebase/PC/firebase_config.json
```

Renseignez vos propres valeurs :

```json
{
  "database_url": "https://<URL_DE_VOTRE_BASE_FIREBASE>",
  "api_key": "<CLE_API_WEB_FIREBASE>",
  "email": "<EMAIL_DU_COMPTE_PC>",
  "password": "<MOT_DE_PASSE_DU_COMPTE_PC>",
  "poll_interval_seconds": 1
}
```

La clé API Web est disponible dans les paramètres du projet Firebase. L'URL doit être l'URL racine de Realtime Database, et non celle d'un sous-chemin.

### Étape 4 — Configurer le compte Firebase du Raspberry Pi

Modifiez :

```text
Version-2-Avec-Firebase/RaspberryPi/firebase_config.json
```

Utilisez la même URL de base et la même clé API Web, mais les identifiants du **compte Raspberry Pi** :

```json
{
  "database_url": "https://<URL_DE_VOTRE_BASE_FIREBASE>",
  "api_key": "<CLE_API_WEB_FIREBASE>",
  "email": "<EMAIL_DU_COMPTE_PI>",
  "password": "<MOT_DE_PASSE_DU_COMPTE_PI>",
  "result_interval_seconds": 1,
  "snapshot_interval_seconds": 30
}
```

Gardez ces deux fichiers privés. Ne les envoyez pas sur GitHub et ne les affichez pas dans des captures d'écran.

### Étape 5 — Démarrer le serveur PC

Depuis `Version-2-Avec-Firebase/PC`, activez l'environnement virtuel puis exécutez :

```powershell
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Au démarrage, la version 2 valide `firebase_config.json` et lance un processus de synchronisation Firebase en arrière-plan. Si les champs requis sont absents ou incorrects, le démarrage échouera.

### Étape 6 — Démarrer le client Raspberry Pi

Sur le Pi, depuis `Version-2-Avec-Firebase/RaspberryPi`, activez l'environnement virtuel puis exécutez :

```bash
python camera_client.py
```

Le Pi démarre la boucle caméra et un processus Firebase en arrière-plan. Les intervalles par défaut sont les suivants :

- Le Pi vérifie les profils environ toutes les 15 secondes.
- Le PC republie les profils lorsque leur révision change et vérifie les changements environ toutes les 5 secondes.
- Les résultats de reconnaissance sont synchronisés environ une fois par seconde.
- Les instantanés JPEG sont envoyés environ toutes les 30 secondes.

Ces intervalles peuvent être configurés dans les deux fichiers `firebase_config.json`.

### Échanges de la version 2

- PC → Firebase : publication des profils enregistrés et de leur révision.
- Firebase → Pi : récupération des profils mis à jour.
- Pi → Firebase : dernier résultat de reconnaissance et instantanés JPEG périodiques.
- Firebase → PC : récupération des résultats et des nouveaux instantanés.
- PC → navigateur : affichage du tableau de bord via le serveur FastAPI local.

En version 2, le Raspberry Pi n'a pas besoin de connaître l'adresse IP locale du PC. Les deux appareils doivent disposer d'un accès Internet à Firebase.

## 9. Vérifier le déploiement

Après le démarrage des deux programmes, vérifiez les points suivants :

- [ ] Le terminal du PC indique que le serveur Uvicorn a démarré.
- [ ] `http://127.0.0.1:8000/health` renvoie `status: online`.
- [ ] Le tableau de bord s'ouvre dans le navigateur.
- [ ] Le Raspberry Pi accède à la caméra avec Picamera2.
- [ ] Les deux fichiers ONNX sont présents à côté de `camera_client.py`.
- [ ] Le Pi indique qu'il a chargé ou synchronisé les profils.
- [ ] Le tableau de bord passe de l'état caméra hors ligne à l'état connecté après réception de données récentes.
- [ ] Le tableau de bord affiche la dernière image et les résultats de reconnaissance.

Pour la version 2, vérifiez également les terminaux du PC et du Pi pour repérer les messages de connexion Firebase, de synchronisation des profils ou les erreurs d'autorisation.

Le tableau de bord considère la caméra comme connectée uniquement lorsqu'il reçoit des données de reconnaissance récentes. Le simple fait que la page web s'ouvre ne signifie pas que le Pi ou Firebase fonctionne correctement.

## 10. Limites identifiées dans les fichiers source

Les points suivants ont été constatés dans les fichiers fournis. Ils doivent être connus avant le déploiement.

### L'enregistrement de nouveaux visages n'est pas implémenté

Le tableau de bord affiche un formulaire d'enregistrement, mais les points d'accès correspondants renvoient HTTP `501` dans les deux serveurs PC :

- `POST /enroll/start`
- `POST /enroll/capture`
- `POST /enroll/finish`

Le tableau de bord ne permet donc pas actuellement d'enregistrer un nouveau visage. La reconnaissance dépend des profils déjà présents dans `familyguard_faces.sqlite3` et, pour la version 2, de leur synchronisation via Firebase. L'interface d'enregistrement ne doit pas être considérée comme une fonction opérationnelle tant que l'enregistrement côté Raspberry Pi n'a pas été développé.

### L'API de la version 1 ne vérifie pas réellement une authentification

Le serveur de la version 1 accepte certains paramètres d'en-tête `x_api_key` facultatifs, mais le code fourni ne les valide pas. Gardez la version 1 sur un réseau local privé de confiance et n'exposez pas le port `8000` sur Internet.

### Firebase n'ajoute pas de connexion utilisateur au tableau de bord

La version 2 authentifie le PC et le Raspberry Pi lors de leurs accès à Realtime Database. En revanche, le tableau de bord FastAPI lui-même ne propose pas de connexion utilisateur. Gardez-le sur un réseau de confiance ou placez-le derrière un VPN ou un proxy inverse correctement authentifié.

### Les données faciales sont sensibles

La base SQLite contient des profils faciaux. La version 2 synchronise également les données de profils via Firebase. Limitez l'accès à la base et au projet Firebase, obtenez le consentement des personnes concernées et appliquez des sauvegardes et des règles de conservation adaptées.

### Les alertes horaires ne prouvent pas une localisation

Une règle hebdomadaire détecte un visage reconnu par la caméra du domicile pendant une plage horaire configurée. Elle ne suit pas la localisation d'une personne et ne prouve pas sa présence dans le lieu attendu. Les reconnaissances peuvent être erronées : toute alerte doit être vérifiée indépendamment.

## 11. Protéger les fichiers locaux et les identifiants

Dans cette archive, la configuration Firebase du PC de la version 2 a été remplacée par un modèle à compléter. Si vous utilisez une ancienne copie contenant un mot de passe réel, modifiez ce mot de passe dans Firebase Authentication avant le déploiement et vérifiez les autorisations du compte.

Ne publiez pas les identifiants, les profils faciaux ou les caches générés. Voici un exemple de fichier `.gitignore` :

```gitignore
.venv/
__pycache__/
*.py[cod]

**/firebase_config.json
**/profiles_cache.json
**/familyguard_faces.sqlite3
```

Conservez une sauvegarde chiffrée distincte de la base de données si vous devez préserver les profils enregistrés.

## 12. Démarrage automatique du client Pi avec systemd (facultatif)

Après avoir vérifié le fonctionnement manuel du client, vous pouvez créer un service `systemd` sur le Raspberry Pi.

Créez le fichier :

```bash
sudo nano /etc/systemd/system/familyguard-pi.service
```

Pour la **version 2**, utilisez ce modèle et remplacez le nom d'utilisateur ainsi que les chemins par les valeurs réelles de votre Raspberry Pi :

```ini
[Unit]
Description=Client Raspberry Pi FamilyGuard AI
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=<NOM_UTILISATEUR_PI>
WorkingDirectory=/home/<NOM_UTILISATEUR_PI>/FamilyGuard/Version-2-Avec-Firebase/RaspberryPi
ExecStart=/home/<NOM_UTILISATEUR_PI>/FamilyGuard/Version-2-Avec-Firebase/RaspberryPi/.venv/bin/python /home/<NOM_UTILISATEUR_PI>/FamilyGuard/Version-2-Avec-Firebase/RaspberryPi/camera_client.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Pour la **version 1**, utilisez le chemin `/home/<NOM_UTILISATEUR_PI>/FamilyGuard/Version-1-Sans-Firebase/PI` à la place du chemin `Version-2-Avec-Firebase/RaspberryPi`, à la fois dans `WorkingDirectory` et dans `ExecStart`.

Activez et démarrez le service :

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now familyguard-pi
```

Consultez les journaux en direct :

```bash
sudo journalctl -u familyguard-pi -f
```

Arrêtez le service avec :

```bash
sudo systemctl stop familyguard-pi
```

Le serveur FastAPI du PC doit également être démarré lorsque le tableau de bord est nécessaire. Sous Windows, le Planificateur de tâches peut lancer la commande Uvicorn à l'ouverture de session ou au démarrage.

## 13. Procédure complète : démarrer FamilyGuard AI de A à Z

Cette section récapitule l'ordre exact de lancement. Gardez les terminaux du PC et du Raspberry Pi ouverts pendant le test.

### A. Préparer les fichiers

1. Décompressez l'archive sur votre PC.
2. Choisissez soit `Version-1-Sans-Firebase`, soit `Version-2-Avec-Firebase`.
3. Téléchargez les modèles ONNX depuis la racine de l'archive :

```bash
python scripts/telecharger_modeles.py --version v1
```

ou :

```bash
python scripts/telecharger_modeles.py --version v2
```

4. Vérifiez que les deux fichiers `.onnx` sont présents dans le dossier Pi de la version sélectionnée.
5. Copiez le dossier de projet choisi (ou toute l'archive) sur le Raspberry Pi. Vous pouvez utiliser une clé USB, SCP ou un partage réseau.

### B. Démarrer la version 1

**Sur le PC Windows — terminal n° 1 :**

```powershell
cd .\Version-1-Sans-Firebase\PC
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Si l'environnement `.venv` existe déjà, ne le recréez pas : activez-le et lancez simplement Uvicorn.

**Sur le PC — relever l'adresse IP :**

Dans un autre terminal Windows :

```powershell
ipconfig
```

Notez l'adresse IPv4 de l'interface reliée au même routeur que le Pi, par exemple `192.168.1.20`.

**Sur le Raspberry Pi — vérifier la caméra :**

```bash
rpicam-hello --list-cameras
```

Sur les anciennes versions de Raspberry Pi OS, la commande peut être `libcamera-hello --list-cameras`.

**Sur le Raspberry Pi — terminal n° 2 :**

```bash
cd ~/FamilyGuard/Version-1-Sans-Firebase/PI
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "numpy<2" opencv-python==4.10.0.84 requests
```

Ouvrez `camera_client.py` et remplacez la valeur de `SERVER` par l'adresse IP du PC :

```python
SERVER = "http://192.168.1.20:8000"
```

Remplacez l'exemple par votre vraie adresse IP. Vérifiez ensuite la connexion :

```bash
curl http://192.168.1.20:8000/health
```

La réponse doit contenir `status` égal à `online`. Enfin, lancez la caméra :

```bash
python camera_client.py
```

Ouvrez sur le PC `http://127.0.0.1:8000`. Depuis un autre appareil du réseau local, ouvrez `http://192.168.1.20:8000` en remplaçant l'adresse par celle du PC.

### C. Démarrer la version 2 avec Firebase

Avant de démarrer les programmes, terminez les six étapes de configuration Firebase de la section 8 : projet, Realtime Database, deux comptes Email/Password, UID, règles de sécurité, fichiers de configuration du PC et du Pi.

**Sur le PC Windows — terminal n° 1 :**

```powershell
cd .\Version-2-Avec-Firebase\PC
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Complétez `firebase_config.json` dans ce dossier avec l'URL racine Realtime Database, la clé API Web, l'e-mail et le mot de passe du compte PC. Démarrez ensuite le serveur :

```powershell
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Le terminal doit indiquer que le serveur écoute via Firebase. Une erreur de configuration Firebase au démarrage signifie qu'il faut corriger le fichier ou les paramètres Firebase avant de continuer.

**Sur le Raspberry Pi — terminal n° 2 :**

```bash
cd ~/FamilyGuard/Version-2-Avec-Firebase/RaspberryPi
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "numpy<2" opencv-python==4.10.0.84 requests
python -m pip install -r requirements-firebase.txt
```

Complétez `firebase_config.json` dans ce dossier avec les mêmes `database_url` et `api_key`, mais les identifiants du compte Pi. Vérifiez que les UID PC et Pi dans les règles Firebase correspondent bien aux deux comptes.

Démarrez ensuite le client :

```bash
python camera_client.py
```

Le Pi démarre le traitement caméra et la synchronisation Firebase en arrière-plan. Le PC et le Pi doivent tous deux accéder à Internet. Aucun réglage d'adresse IP locale du PC n'est requis dans le client de la version 2.

### D. Ce que vous devez voir lorsque tout fonctionne

- Le navigateur affiche le tableau de bord FamilyGuard AI.
- Le terminal du Pi affiche les messages de démarrage de la caméra et des cycles de détection.
- Le Pi affiche le nombre de profils synchronisés lorsqu'il en reçoit.
- En version 1, le Pi affiche `Connecting to FamilyGuard PC` puis `Profiles synchronized`.
- En version 2, le PC journalise la connexion Firebase et le Pi synchronise les profils depuis Firebase.
- Après réception de résultats récents, le tableau de bord affiche l'état de la caméra, les événements et le dernier instantané.

Pour arrêter le programme Pi, appuyez sur `Ctrl+C` dans son terminal. Pour arrêter le serveur PC, appuyez sur `Ctrl+C` dans son terminal.

### E. Écran LCD facultatif

Le programme tente d'initialiser un écran LCD 16×2 PCF8574 à l'adresse I²C `0x27`. Si l'écran n'est pas connecté ou si sa bibliothèque n'est pas installée, le programme affiche un avertissement dans le terminal mais continue la reconnaissance.

Pour l'utiliser :

```bash
sudo raspi-config
```

Activez **Interface Options → I2C**, puis installez :

```bash
python -m pip install RPLCD
```

Le code affiche notamment un message d'attente et un message de salutation lorsqu'un profil est reconnu.

### F. Important : profils déjà enregistrés et ajout de personnes

Les deux bases SQLite fournies contiennent déjà un profil enregistré. Le Pi télécharge les vecteurs faciaux depuis le PC (version 1) ou Firebase (version 2) et les utilise pour comparer les visages capturés.

**L'ajout de nouveaux profils n'est pas encore fonctionnel dans les versions fournies.** Les routes `/enroll/start`, `/enroll/capture` et `/enroll/finish` renvoient HTTP `501`. Le formulaire d'enregistrement visible dans le tableau de bord est donc une interface non finalisée. Ne supprimez pas le fichier SQLite si vous souhaitez conserver le profil fourni. Si vous devez ajouter d'autres personnes, cette fonctionnalité devra être développée avant de pouvoir les enregistrer normalement depuis l'interface.

## 14. Dépannage

| Problème | Vérifications à effectuer |
|---|---|
| `Missing model` / modèle manquant | Téléchargez les deux fichiers ONNX et placez-les à côté de `camera_client.py`. Vérifiez l'orthographe et les majuscules. |
| `FaceDetectorYN` ou `FaceRecognizerSF` absent | Vérifiez la version d'OpenCV et installez une version compatible dans l'environnement virtuel du Pi. |
| `Cannot reach PC` en version 1 | Vérifiez l'adresse IP dans `SERVER`, le port `8000`, le pare-feu Windows et la connexion des deux appareils au même réseau local. |
| Le tableau de bord indique que la caméra est hors ligne | Vérifiez que le client Pi fonctionne et que des données récentes arrivent au PC ou dans Firebase. |
| Erreur de connexion Firebase | Vérifiez que l'authentification Email/Password est activée et que les identifiants du compte sont corrects. |
| Firebase renvoie `Permission denied` | Vérifiez l'URL de la base et remplacez les UID fictifs des règles par les UID réels des comptes PC et Pi. |
| Échec de l'initialisation de la caméra | Vérifiez le branchement de la caméra, la version de Raspberry Pi OS, l'installation de Picamera2 et la compatibilité de la caméra. |
| Le bouton d'enregistrement renvoie `501` | Limite connue de cette version du code : l'enregistrement côté Raspberry Pi n'est pas encore implémenté. |
| Le tableau de bord fonctionne sur le PC mais pas depuis un autre appareil | Vérifiez l'adresse IP privée du PC, le pare-feu et le lancement du serveur avec `--host 0.0.0.0`. |

## 15. Références officielles utiles

- [Documentation Raspberry Pi — logiciel caméra et Picamera2](https://www.raspberrypi.com/documentation/accessories/camera-software.html)
- [Projet Picamera2 et notes d'installation](https://github.com/raspberrypi/picamera2)
- [Firebase Realtime Database — configuration REST](https://firebase.google.com/docs/database/rest/start)
- [Firebase Realtime Database — règles de sécurité](https://firebase.google.com/docs/database/security/)
- [Firebase — authentification REST](https://firebase.google.com/docs/database/rest/auth)
- [OpenCV Zoo — détecteur de visages YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [OpenCV Zoo — reconnaissance faciale SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

---

## Résumé du déploiement

1. Démarrez le serveur FastAPI sur le PC.
2. Configurez le mode de communication choisi.
3. Installez les dépendances caméra et les deux modèles ONNX sur le Raspberry Pi.
4. Lancez `camera_client.py` sur le Raspberry Pi.
5. Vérifiez la connexion, les profils synchronisés et l'arrivée des images dans le tableau de bord.

**Choix rapide :** utilisez la version 1 pour une installation directe sur le même réseau local ; utilisez la version 2 pour une synchronisation par Firebase entre des réseaux différents.
