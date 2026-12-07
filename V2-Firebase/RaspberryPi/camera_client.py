"""
FamilyGuard AI V5 — Client Raspberry Pi pour la détection et la reconnaissance faciales.

Le Raspberry Pi effectue localement :
- la capture des images de la caméra ;
- la détection des visages avec YuNet ;
- la reconnaissance des personnes avec SFace ;
- l'affichage des résultats sur l'écran LCD (si disponible).

Les profils et les résultats sont synchronisés avec le serveur via PiCloud.
"""

# ============================================================
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ============================================================

import json
import os
import time

import cv2
import numpy as np

# Fonctions et classes propres au projet FamilyGuard AI.
from firebase_transport import load_config
from pi_cloud import PiCloud

# Interface de contrôle de la caméra Raspberry Pi.
from picamera2 import Picamera2


# ============================================================
# 2. CONFIGURATION GÉNÉRALE
# ============================================================

# Répertoire dans lequel se trouve ce script.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Chemins des modèles ONNX utilisés par OpenCV :
# YuNet sert à détecter les visages et SFace à les reconnaître.
DETECTION_MODEL = os.path.join(BASE_DIR, "face_detection_yunet_2023mar.onnx")
RECOGNITION_MODEL = os.path.join(BASE_DIR, "face_recognition_sface_2021dec.onnx")

# Résolution des images capturées par la caméra.
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Fréquence cible de traitement : environ 3 images par seconde.
FPS = 3.0

# Score minimal de détection accepté par le détecteur YuNet.
DETECTION_SCORE_THRESHOLD = 0.45

# Score de similarité cosinus minimal pour accepter une identité.
# Une correspondance dont le score est inférieur à cette valeur
# sera considérée comme inconnue.
LOCAL_MATCH_THRESHOLD = 0.15

# Période entre deux actualisations des profils depuis le serveur.
PROFILE_REFRESH_SECONDS = 15

# Durée pendant laquelle le prénom reste affiché sur le LCD
# après la dernière reconnaissance réussie.
LCD_GREETING_HOLD_SECONDS = 5.0


# ============================================================
# 3. INITIALISATION DE L'ÉCRAN LCD (OPTIONNEL)
# ============================================================

# Le système peut fonctionner sans écran LCD.
# Si le module ou sa bibliothèque n'est pas disponible,
# la détection et la reconnaissance continuent normalement.
lcd = None

try:
    from RPLCD.i2c import CharLCD

    # Initialise un écran LCD I2C PCF8574 à l'adresse 0x27.
    # L'écran possède 16 colonnes et 2 lignes.
    lcd = CharLCD("PCF8574", 0x27, cols=16, rows=2)

    # Affiche un message pendant le démarrage du système.
    lcd.clear()
    lcd.write_string("FamilyGuard AI")
    lcd.cursor_pos = (1, 0)
    lcd.write_string("Demarrage...")

except Exception as exc:
    # Une erreur LCD ne doit pas arrêter le programme principal.
    print(f"LCD unavailable: {exc}", flush=True)


def lcd_message(message):
    """
    Affiche un message sur l'écran LCD lorsqu'il est disponible.

    Le texte est limité à 16 caractères pour tenir sur une ligne
    de l'écran configuré.
    """

    # Ne rien faire si l'écran LCD n'a pas pu être initialisé.
    if lcd is None:
        return

    try:
        lcd.clear()
        lcd.write_string(str(message)[:16])

    except Exception as exc:
        # Signale l'erreur sans interrompre la reconnaissance faciale.
        print(f"LCD error: {exc}", flush=True)


# ============================================================
# 4. CHARGEMENT ET VALIDATION DES PROFILS FACIAUX
# ============================================================

def parse_profiles(data):
    """
    Convertit les profils reçus du serveur en vecteurs NumPy.

    Chaque échantillon facial doit être un vecteur de 128 valeurs
    numériques finies, au format attendu par le modèle SFace.

    Retourne :
        profiles : dictionnaire {nom: liste de vecteurs faciaux}
        threshold : seuil de similarité utilisé sur le Raspberry Pi
    """

    profiles = {}

    # Parcourt les profils transmis dans la réponse du serveur.
    for item in data.get("profiles", []):

        # Récupère le nom et les échantillons associés.
        name = str(item.get("name", "")).strip()
        samples = item.get("samples", [])

        vectors = []

        for sample in samples:

            # Convertit l'échantillon en tableau NumPy float32
            # et le met sous la forme d'une ligne (1, nombre_de_valeurs).
            vector = np.asarray(sample, dtype=np.float32).reshape(1, -1)

            # Accepte uniquement les vecteurs de 128 dimensions
            # qui ne contiennent ni NaN ni valeurs infinies.
            if vector.shape[1] == 128 and np.all(np.isfinite(vector)):
                vectors.append(vector)

        # Ajoute le profil uniquement si le nom et les vecteurs sont valides.
        if name and vectors:
            profiles[name] = vectors

    # Utilise le seuil défini pour le Raspberry Pi plutôt que
    # celui éventuellement configuré sur le serveur PC.
    return profiles, LOCAL_MATCH_THRESHOLD


# ============================================================
# 5. FONCTION PRINCIPALE
# ============================================================

def main():
    """
    Démarre le système de vision FamilyGuard AI sur le Raspberry Pi.

    Cette fonction initialise les modèles, la connexion cloud,
    la caméra et l'écran LCD, puis exécute en continu la détection,
    la reconnaissance et l'envoi des résultats.
    """

    # --------------------------------------------------------
    # 5.1 Vérification de la présence des modèles ONNX
    # --------------------------------------------------------

    # Le programme ne peut pas fonctionner sans les deux modèles.
    # Ils doivent être placés dans le même répertoire que ce script.
    for model_path in (DETECTION_MODEL, RECOGNITION_MODEL):

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Missing model: {model_path}. Put both ONNX files beside camera_client.py."
            )

    # Vérifie que la version d'OpenCV installée contient les modules
    # YuNet (FaceDetectorYN) et SFace (FaceRecognizerSF).
    if not hasattr(cv2, "FaceDetectorYN") or not hasattr(cv2, "FaceRecognizerSF"):
        raise RuntimeError(
            "This OpenCV build does not provide FaceDetectorYN / FaceRecognizerSF."
        )

    # --------------------------------------------------------
    # 5.2 Création du détecteur YuNet et du reconnaisseur SFace
    # --------------------------------------------------------

    # Initialise YuNet avec :
    # - le chemin du modèle de détection ;
    # - la résolution de traitement ;
    # - le seuil minimal de confiance ;
    # - les paramètres de non-maximum suppression et le nombre maximal
    #   de détections conservées.
    detector = cv2.FaceDetectorYN.create(
        DETECTION_MODEL,
        "",
        (CAMERA_WIDTH, CAMERA_HEIGHT),
        DETECTION_SCORE_THRESHOLD,
        0.3,
        5000,
    )

    # Charge le modèle SFace qui extrait les caractéristiques faciales
    # et permet de comparer un visage avec les profils enregistrés.
    recognizer = cv2.FaceRecognizerSF.create(RECOGNITION_MODEL, "")

    # --------------------------------------------------------
    # 5.3 Initialisation de la synchronisation avec le serveur
    # --------------------------------------------------------

    # Charge la configuration de connexion (par exemple Firebase).
    cfg = load_config()

    # Crée le composant chargé d'échanger les profils, les images
    # et les résultats de reconnaissance avec le serveur.
    cloud = PiCloud(cfg, PROFILE_REFRESH_SECONDS)

    # Profils disponibles localement sur le Raspberry Pi.
    profiles = {}

    # Seuil de reconnaissance initial, utilisé avant la première synchronisation.
    threshold = LOCAL_MATCH_THRESHOLD

    # Version du dernier ensemble de profils reçu.
    # None signifie qu'aucune synchronisation n'a encore été effectuée.
    profile_revision = None

    # Heure à partir de laquelle une nouvelle image JPEG pourra être envoyée.
    next_snapshot = 0.0

    # --------------------------------------------------------
    # 5.4 Variables de gestion de l'affichage LCD
    # --------------------------------------------------------

    # Dernier texte envoyé à l'écran : évite de réécrire le même message.
    last_lcd_text = None

    # Nom de la dernière personne reconnue et date limite d'affichage.
    greeting_name = None
    greeting_until = 0.0

    # --------------------------------------------------------
    # 5.5 Initialisation de la caméra Raspberry Pi
    # --------------------------------------------------------

    camera = Picamera2()

    # Configure la caméra en mode vidéo avec la résolution choisie.
    # RGB888 indique le format couleur des images capturées.
    # Le tampon de quatre images aide à gérer le flux de la caméra.
    camera.configure(
        camera.create_video_configuration(
            main={"size": (CAMERA_WIDTH, CAMERA_HEIGHT), "format": "RGB888"},
            buffer_count=4,
        )
    )

    # Démarre la caméra et laisse deux secondes de stabilisation.
    camera.start()
    time.sleep(2)

    # Démarre le service de communication avec le serveur.
    cloud.start()

    print("FamilyGuard Pi AI running via Firebase", flush=True)
    lcd_message("En attente...")

    # ========================================================
    # 6. BOUCLE PRINCIPALE DE TRAITEMENT VIDÉO
    # ========================================================

    try:
        while True:

            # Mesure le début du cycle afin de respecter la fréquence FPS.
            cycle_start = time.monotonic()

            try:
                # ------------------------------------------------
                # 6.1 Synchronisation des profils faciaux
                # ------------------------------------------------

                # Récupère la version courante des profils disponibles
                # sur le serveur.
                state = cloud.profiles()

                # Si les profils ne sont pas encore disponibles,
                # affiche un message et réessaie au cycle suivant.
                if state is None:
                    lcd_message("Sync profils...")
                    time.sleep(1)
                    continue

                # Recharge les profils uniquement si leur version a changé.
                if state[0] != profile_revision:
                    profiles, threshold = parse_profiles(state[1])
                    profile_revision = state[0]

                    print(
                        f"Profiles synchronized: {len(profiles)}",
                        flush=True
                    )

                # ------------------------------------------------
                # 6.2 Capture et préparation de l'image
                # ------------------------------------------------

                # Capture une image depuis la caméra au format RGB.
                rgb = camera.capture_array()

                # Convertit RGB en BGR, format couleur utilisé par OpenCV.
                frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                # Récupère la hauteur et la largeur réelles de l'image.
                height, width = frame.shape[:2]

                # Informe le détecteur de la taille de l'image à analyser.
                detector.setInputSize((width, height))

                # ------------------------------------------------
                # 6.3 Détection des visages avec YuNet
                # ------------------------------------------------

                # Démarre le chronométrage des opérations d'IA.
                inference_start = time.perf_counter()

                # Exécute la détection des visages dans l'image.
                _, detections = detector.detect(frame)

                # Si aucun visage n'est trouvé, utilise une liste vide.
                faces = [] if detections is None else detections

                # Ces listes contiendront les résultats de chaque visage.
                people = []
                detection_scores = []

                # ------------------------------------------------
                # 6.4 Reconnaissance de chaque visage avec SFace
                # ------------------------------------------------

                # Traite les visages détectés un par un.
                for face_index, face in enumerate(faces, start=1):

                    # Récupère les coordonnées et dimensions du rectangle facial.
                    x, y, face_width, face_height = [
                        int(value) for value in face[:4]
                    ]

                    # Le score de confiance de YuNet se trouve à l'indice 14.
                    detection_confidence = float(face[14])

                    # Conserve le score pour l'envoyer au serveur.
                    detection_scores.append(round(detection_confidence, 3))

                    # Par défaut, le visage est considéré comme inconnu.
                    best_name = "Unknown"

                    # -1 indique qu'aucun score de comparaison n'a encore été calculé.
                    best_similarity = -1.0

                    try:
                        # Aligne et recadre le visage selon les points de repère détectés.
                        aligned_face = recognizer.alignCrop(frame, face)

                        # Extrait le vecteur de caractéristiques faciales (embedding).
                        live_feature = recognizer.feature(aligned_face).copy()

                        # Compare le visage courant avec chaque profil enregistré.
                        for candidate_name, saved_samples in profiles.items():

                            # Calcule la similarité cosinus entre le visage courant
                            # et chacun des échantillons enregistrés pour cette personne.
                            sample_scores = [
                                float(
                                    recognizer.match(
                                        live_feature,
                                        saved_feature,
                                        cv2.FaceRecognizerSF_FR_COSINE,
                                    )
                                )
                                for saved_feature in saved_samples
                            ]

                            # Retient le meilleur score obtenu pour ce profil.
                            if sample_scores:
                                candidate_score = max(sample_scores)

                                # Mémorise le profil qui présente la meilleure similarité.
                                if candidate_score > best_similarity:
                                    best_name = candidate_name
                                    best_similarity = candidate_score

                        # ------------------------------------------------
                        # Diagnostic de la comparaison des profils
                        # ------------------------------------------------

                        # Si aucun échantillon exploitable n'a été comparé,
                        # signale ce problème dans la console.
                        if best_similarity < 0:
                            print(
                                f"Face {face_index}: no usable saved embeddings; "
                                f"registered profiles={list(profiles.keys())}",
                                flush=True,
                            )

                        else:
                            # Affiche le meilleur profil, le score obtenu,
                            # le seuil requis et le résultat de l'acceptation.
                            print(
                                f"Face {face_index}: best={best_name} "
                                f"similarity={best_similarity:.4f} "
                                f"threshold={threshold:.4f} "
                                f"accepted={best_similarity >= threshold}",
                                flush=True,
                            )

                        # Si le meilleur score est inférieur au seuil,
                        # le visage n'est pas associé à un profil connu.
                        if best_similarity < threshold:
                            best_name = "Unknown"

                    except cv2.error as exc:
                        # En cas d'erreur OpenCV, évite de bloquer le cycle :
                        # le visage est traité comme inconnu.
                        print(
                            f"SFace error on face {face_index}: {exc}",
                            flush=True
                        )
                        best_name = "Unknown"
                        best_similarity = 0.0

                    # Ajoute les informations du visage à la liste des résultats.
                    people.append(
                        {
                            "name": best_name,
                            "similarity": round(max(0.0, best_similarity), 4),
                            "detection_confidence": round(detection_confidence, 3),
                        }
                    )

                    # ------------------------------------------------
                    # 6.5 Annotation de l'image pour le tableau de bord
                    # ------------------------------------------------

                    # Vert pour une personne reconnue, orange pour un visage inconnu.
                    color = (
                        (38, 220, 120)
                        if best_name != "Unknown"
                        else (20, 165, 255)
                    )

                    # Dessine un rectangle autour du visage détecté.
                    cv2.rectangle(
                        frame,
                        (x, y),
                        (x + face_width, y + face_height),
                        color,
                        2,
                    )

                    # Affiche le nom reconnu ou "Unknown" au-dessus du rectangle.
                    cv2.putText(
                        frame,
                        best_name,
                        (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        2,
                    )

                # ------------------------------------------------
                # 6.6 Calcul du temps d'inférence
                # ------------------------------------------------

                # Mesure le temps total consacré à la détection
                # et à la reconnaissance des visages, en millisecondes.
                inference_ms = round(
                    (time.perf_counter() - inference_start) * 1000,
                    1
                )

                # Extrait les noms des personnes reconnues (hors Unknown).
                known_names = [
                    person["name"]
                    for person in people
                    if person["name"] != "Unknown"
                ]

                # ------------------------------------------------
                # 6.7 Mise à jour du message LCD
                # ------------------------------------------------

                now = time.monotonic()

                if known_names:
                    # Affiche immédiatement le premier nom reconnu.
                    # Prolonge l'affichage de cinq secondes à chaque reconnaissance.
                    greeting_name = known_names[0]
                    greeting_until = now + LCD_GREETING_HOLD_SECONDS
                    lcd_text = ("Bonjour " + greeting_name)[:16]

                elif greeting_name is not None and now < greeting_until:
                    # Conserve temporairement le dernier message de bienvenue
                    # malgré une détection manquée ou une image contenant un inconnu.
                    lcd_text = ("Bonjour " + greeting_name)[:16]

                else:
                    # Le délai d'affichage est terminé : efface le nom mémorisé.
                    greeting_name = None

                    if people:
                        # Un visage est présent, mais aucun profil enregistré
                        # n'a atteint le seuil de similarité configuré.
                        lcd_text = "Undetected"
                    else:
                        # Aucun visage n'est détecté dans l'image.
                        lcd_text = "En attente..."

                # Actualise l'écran uniquement si le texte a changé.
                if lcd_text != last_lcd_text:
                    lcd_message(lcd_text)
                    last_lcd_text = lcd_text

                # ------------------------------------------------
                # 6.8 Préparation périodique d'une image JPEG
                # ------------------------------------------------

                # Par défaut, aucune image n'est envoyée pendant ce cycle.
                jpeg_bytes = None

                # N'encode une image que lorsque l'intervalle configuré
                # par PiCloud autorise l'envoi d'un nouvel instantané.
                if time.monotonic() >= next_snapshot:

                    # Encode l'image annotée au format JPEG avec une qualité de 65.
                    encoded, jpeg = cv2.imencode(
                        ".jpg",
                        frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 65]
                    )

                    if encoded:
                        # Convertit l'image encodée en bytes pour son transfert.
                        jpeg_bytes = jpeg.tobytes()

                        # Calcule l'instant auquel le prochain instantané sera autorisé.
                        next_snapshot = (
                            time.monotonic() + cloud.snapshot_interval
                        )

                # ------------------------------------------------
                # 6.9 Envoi des résultats au serveur
                # ------------------------------------------------

                # Transmet les personnes détectées, les scores, le temps d'IA
                # et éventuellement l'image JPEG au composant de communication.
                cloud.submit(
                    people,
                    detection_scores,
                    inference_ms,
                    jpeg_bytes
                )

                # Prépare un résumé lisible des personnes détectées.
                # Remplace le nom interne "Unknown" par "Undetected" dans le journal.
                names_text = ", ".join(
                    "Undetected" if person["name"] == "Unknown" else person["name"]
                    for person in people
                ) or "-"

                # Affiche le nombre de visages, les identités et le temps d'inférence.
                print(
                    f"Faces: {len(people)} | People: {names_text} | AI: {inference_ms} ms",
                    flush=True,
                )

            except Exception as exc:
                # Une erreur pendant un cycle est journalisée.
                # La boucle principale continue au cycle suivant.
                print(
                    f"Processing error: {type(exc).__name__}: {exc}",
                    flush=True
                )

            # Attend le temps nécessaire pour respecter la fréquence FPS.
            # Si le traitement a déjà dépassé la durée cible du cycle,
            # max(0, ...) évite un délai négatif.
            time.sleep(
                max(0, (1.0 / FPS) - (time.monotonic() - cycle_start))
            )

    # ========================================================
    # 7. ARRÊT PROPRE DU SYSTÈME
    # ========================================================

    except KeyboardInterrupt:
        # Permet un arrêt normal avec Ctrl+C.
        print("Stopping FamilyGuard Pi AI", flush=True)

    finally:
        # Libère les ressources même si une erreur ou un arrêt survient.
        camera.stop()
        cloud.close()

        # Affiche un message final si l'écran LCD est disponible.
        if lcd is not None:
            try:
                lcd.clear()
                lcd.write_string("FamilyGuard stop")
            except Exception:
                # Ignore une dernière erreur LCD pendant l'arrêt.
                pass


# ============================================================
# 8. POINT D'ENTRÉE DU PROGRAMME
# ============================================================

# N'exécute main() que si ce fichier est lancé directement.
# Cela permet également d'importer ses fonctions depuis un autre module
# sans démarrer automatiquement la caméra.
if __name__ == "__main__":
    main()
