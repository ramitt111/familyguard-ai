"""
Synchronisation Firebase en arrière-plan pour FamilyGuard AI.

Objectif principal :
La caméra et les traitements d'intelligence artificielle ne doivent jamais
attendre une réponse du réseau. Cette classe place donc les opérations Firebase
dans un thread séparé.

Le thread d'arrière-plan s'occupe de :
- récupérer périodiquement les profils faciaux depuis Firebase ;
- conserver une copie locale des profils pour permettre un démarrage plus rapide ;
- envoyer périodiquement les résultats de reconnaissance ;
- envoyer les instantanés JPEG lorsqu'ils sont disponibles.

Le programme de capture et de reconnaissance peut appeler submit() sans
effectuer lui-même de requête réseau.
"""

# ============================================================
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ============================================================

import base64
import json
import os
import threading
import time
import uuid
from pathlib import Path

# Client REST Firebase défini dans le module firebase_transport.py.
from firebase_transport import Firebase


# ============================================================
# 2. CLASSE DE SYNCHRONISATION AVEC FIREBASE
# ============================================================

class PiCloud:
    """
    Gère les échanges entre le Raspberry Pi et Firebase en arrière-plan.

    Une instance possède :
        firebase         : client REST authentifié ;
        profile_interval : délai entre deux vérifications des profils ;
        result_interval  : délai entre deux cycles d'envoi des résultats ;
        snapshot_interval: intervalle configuré entre les instantanés caméra ;
        cache            : fichier local contenant les profils synchronisés ;
        lock             : protège les données partagées entre threads ;
        stop             : événement permettant de demander l'arrêt du thread ;
        profile_state    : dernière version des profils chargée ;
        latest           : dernier résultat de reconnaissance à envoyer ;
        snapshot         : dernier instantané JPEG à envoyer ;
        sent_snapshot_id : identifiant du dernier instantané envoyé ;
        thread           : thread chargé de la synchronisation réseau.
    """

    def __init__(self, cfg, profile_interval=15):
        """
        Initialise le client cloud et prépare les données de synchronisation.

        Paramètres :
            cfg :
                Configuration Firebase déjà chargée et validée.

            profile_interval :
                Nombre de secondes entre deux vérifications des profils.
                La valeur par défaut est de 15 secondes.

        Cette méthode tente également de charger le cache local des profils.
        Ainsi, le système peut disposer de profils dès le démarrage, sans
        attendre obligatoirement la première synchronisation réseau.
        """

        # Conserve la configuration utilisée par le client Firebase.
        self.cfg = cfg

        # Crée une instance du client REST Firebase.
        self.firebase = Firebase(cfg)

        # Intervalle entre deux synchronisations des profils.
        self.profile_interval = profile_interval

        # Intervalle minimal entre deux envois de résultats.
        # La valeur est lue depuis la configuration et ne peut pas être
        # inférieure à 0,33 seconde.
        self.result_interval = max(
            0.33,
            float(cfg.get('result_interval_seconds', 1))
        )

        # Intervalle minimal entre deux instantanés de la caméra.
        # La valeur par défaut est de 30 secondes, avec un minimum de 0,33 s.
        self.snapshot_interval = max(
            0.33,
            float(cfg.get('snapshot_interval_seconds', 30))
        )

        # Fichier local utilisé pour mettre en cache les profils faciaux.
        # Il se trouve dans le même répertoire que ce module.
        self.cache = Path(__file__).with_name('profiles_cache.json')

        # Verrou utilisé pour protéger les variables partagées entre
        # le thread de reconnaissance et le thread de synchronisation.
        self.lock = threading.Lock()

        # Événement utilisé pour demander l'arrêt du thread d'arrière-plan.
        self.stop = threading.Event()

        # Contiendra un tuple (revision, payload) pour les profils chargés.
        # None signifie qu'aucun profil n'est encore disponible.
        self.profile_state = None

        # Dernier résultat de reconnaissance transmis par le programme caméra.
        self.latest = None

        # Dernier instantané JPEG transmis par le programme caméra.
        self.snapshot = None

        # Identifiant du dernier instantané envoyé avec succès.
        self.sent_snapshot_id = None

        # Crée le thread qui exécutera la méthode run().
        # daemon=True permet au processus de ne pas rester bloqué uniquement
        # à cause de ce thread lors de la fermeture de l'application.
        self.thread = threading.Thread(
            target=self.run,
            daemon=True
        )

        # --------------------------------------------------------
        # 2.1 Chargement du cache local des profils
        # --------------------------------------------------------

        try:
            # Lit le fichier cache et convertit son contenu JSON en dictionnaire.
            data = json.loads(
                self.cache.read_text(encoding='utf-8')
            )

            # Vérifie que le cache correspond bien au projet Firebase
            # et au compte utilisés par cette instance.
            # Cela évite de réutiliser les profils d'une autre configuration.
            if (
                data['database_url'] == cfg['database_url']
                and data['email'] == cfg['email']
            ):

                # Restaure la révision et les données des profils.
                self.profile_state = (
                    data['revision'],
                    data['payload']
                )

                print('Loaded cached profiles', flush=True)

        except (OSError, ValueError, KeyError, TypeError):
            # Le cache peut être absent, illisible ou incomplet.
            # Dans ce cas, le programme continuera et tentera de récupérer
            # les profils directement depuis Firebase.
            pass

    # ========================================================
    # 3. DÉMARRAGE DU THREAD DE SYNCHRONISATION
    # ========================================================

    def start(self):
        """
        Démarre le thread chargé des communications Firebase.

        La méthode run() sera exécutée en parallèle du traitement caméra.
        """
        self.thread.start()

    # ========================================================
    # 4. ARRÊT DU THREAD ET FERMETURE DU CLIENT FIREBASE
    # ========================================================

    def close(self):
        """
        Demande l'arrêt du thread et attend sa terminaison.

        L'événement stop est activé afin que la boucle run() puisse
        quitter proprement. Le programme attend au maximum 12 secondes.
        """

        # Signale au thread qu'il doit s'arrêter.
        self.stop.set()

        # Attend la fin du thread pendant 12 secondes au maximum.
        # La session Firebase sera fermée dans le bloc finally de run().
        self.thread.join(timeout=12)

    # ========================================================
    # 5. ACCÈS AUX PROFILS SYNCHRONISÉS
    # ========================================================

    def profiles(self):
        """
        Retourne l'état actuel des profils faciaux.

        Le résultat est un tuple :
            (revision, payload)

        Si aucun profil n'a encore été chargé, retourne None.

        Le verrou garantit que le programme caméra ne lit pas
        profile_state pendant qu'il est remplacé par le thread cloud.
        """

        with self.lock:
            return self.profile_state

    # ========================================================
    # 6. TRANSMISSION DES RÉSULTATS DEPUIS LE PROGRAMME CAMÉRA
    # ========================================================

    def submit(self, people, scores, inference_ms, jpeg=None):
        """
        Dépose les derniers résultats à envoyer vers Firebase.

        Cette méthode ne réalise aucune requête réseau.
        Elle met simplement à jour les données partagées, qui seront
        envoyées plus tard par le thread d'arrière-plan.

        Paramètres :
            people :
                Liste des personnes détectées et reconnues.

            scores :
                Scores de confiance associés aux détections.

            inference_ms :
                Durée du traitement IA en millisecondes.

            jpeg :
                Image JPEG facultative à envoyer comme instantané.

        Chaque résultat et chaque instantané reçoivent un identifiant UUID
        afin de pouvoir distinguer les nouvelles données des données déjà
        envoyées.
        """

        with self.lock:

            # Remplace le résultat précédent par le résultat le plus récent.
            # L'identifiant unique permet de savoir si ce résultat a déjà été envoyé.
            # time.monotonic() sert à mesurer son ancienneté.
            self.latest = (
                uuid.uuid4().hex,
                time.monotonic(),
                people,
                scores,
                inference_ms
            )

            # Si une image JPEG est fournie, la conserve comme instantané courant.
            # Une nouvelle image remplace l'ancienne si elle n'a pas encore été envoyée.
            if jpeg is not None:
                self.snapshot = (
                    uuid.uuid4().hex,
                    time.monotonic(),
                    jpeg
                )

    # ========================================================
    # 7. SYNCHRONISATION DES PROFILS DEPUIS FIREBASE
    # ========================================================

    def sync_profiles(self):
        """
        Vérifie si les profils faciaux ont été modifiés sur Firebase.

        Fonctionnement :
        1. Lit la révision actuelle des profils.
        2. Compare cette révision avec celle déjà chargée localement.
        3. Si elle a changé, télécharge le contenu des profils.
        4. Vérifie la structure des données reçues.
        5. Met à jour l'état local des profils.
        6. Enregistre les profils dans le cache local.

        Cette méthode est appelée périodiquement par le thread run().
        """

        # Récupère uniquement la version des profils.
        # Cette lecture légère permet de détecter une modification
        # sans télécharger systématiquement tous les échantillons.
        revision = self.firebase.get(
            'familyguard/profiles/revision'
        )

        # Récupère l'état des profils actuellement en mémoire.
        current = self.profiles()

        # Si aucune révision n'est disponible, ou si la version reçue
        # est identique à celle déjà chargée, aucune mise à jour n'est nécessaire.
        if not revision or (current and current[0] == revision):
            return

        # La révision a changé : télécharge le contenu complet des profils.
        bundle = self.firebase.get(
            'familyguard/profiles'
        )

        # Le contenu des profils est stocké sous forme de chaîne JSON
        # dans le champ payload_json. On le convertit en dictionnaire Python.
        payload = json.loads(
            bundle['payload_json']
        )

        # Vérifie que le contenu comporte bien une liste de profils.
        # Une structure incorrecte est considérée comme une erreur.
        if not isinstance(payload.get('profiles'), list):
            raise ValueError('Invalid profile payload')

        # --------------------------------------------------------
        # 7.1 Mise à jour des profils en mémoire
        # --------------------------------------------------------

        with self.lock:

            # Remplace l'ancien état par la nouvelle révision et son contenu.
            # Le verrou protège l'accès concurrent depuis le programme caméra.
            self.profile_state = (
                bundle['revision'],
                payload
            )

        # --------------------------------------------------------
        # 7.2 Enregistrement du cache local
        # --------------------------------------------------------

        try:
            # Utilise un fichier temporaire avant le remplacement du cache.
            # Cela limite le risque de laisser un fichier cache partiellement écrit.
            temp = self.cache.with_suffix('.tmp')

            # Ouvre le fichier temporaire en écriture.
            # Les permissions 0o600 limitent son accès au propriétaire du fichier.
            fd = os.open(
                temp,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                0o600
            )

            # Convertit le descripteur en fichier texte puis écrit le JSON.
            with os.fdopen(fd, 'w', encoding='utf-8') as f:

                json.dump(
                    {
                        'database_url': self.cfg['database_url'],
                        'email': self.cfg['email'],
                        'revision': bundle['revision'],
                        'payload': payload
                    },
                    f
                )

            # Remplace le cache précédent par le nouveau fichier.
            # os.replace effectue le remplacement au niveau du système de fichiers.
            os.replace(temp, self.cache)

        except OSError:
            # Une erreur d'écriture du cache ne bloque pas la synchronisation :
            # les profils sont déjà disponibles en mémoire.
            print(
                'Could not save local profile cache',
                flush=True
            )

        print(
            'Firebase profiles synchronized',
            flush=True
        )

    # ========================================================
    # 8. BOUCLE DE SYNCHRONISATION EN ARRIÈRE-PLAN
    # ========================================================

    def run(self):
        """
        Boucle principale du thread de synchronisation Firebase.

        Cette boucle réalise périodiquement deux tâches principales :
            - synchroniser les profils ;
            - envoyer les résultats de reconnaissance et les images.

        Elle utilise time.monotonic() pour gérer les intervalles sans
        dépendre des changements de l'horloge système.

        Les erreurs sont journalisées et la boucle attend trois secondes
        avant de réessayer. Le traitement caméra reste indépendant de
        ces opérations réseau.
        """

        # Dates auxquelles les prochaines synchronisations seront exécutées.
        # La valeur 0 provoque une première exécution immédiate.
        next_profile = 0
        next_result = 0

        # Identifiant du dernier résultat de reconnaissance envoyé.
        sent_result = None

        try:
            # Continue tant que l'événement d'arrêt n'a pas été activé.
            while not self.stop.is_set():

                try:
                    # Heure monotone courante utilisée pour les comparaisons
                    # de durée et les intervalles de synchronisation.
                    now = time.monotonic()

                    # ------------------------------------------------
                    # 8.1 Synchronisation périodique des profils
                    # ------------------------------------------------

                    # Si l'heure de la prochaine synchronisation est atteinte,
                    # vérifie les modifications des profils sur Firebase.
                    if now >= next_profile:

                        self.sync_profiles()

                        # Programme la prochaine vérification des profils.
                        next_profile = (
                            time.monotonic() + self.profile_interval
                        )

                    # ------------------------------------------------
                    # 8.2 Envoi périodique des résultats et des images
                    # ------------------------------------------------

                    # N'entre dans ce bloc que lorsque le délai entre
                    # deux cycles d'envoi des résultats est écoulé.
                    if now >= next_result:

                        # Copie les références des dernières données sous verrou.
                        # Le verrou est libéré avant les requêtes réseau afin
                        # que submit() puisse continuer à fonctionner rapidement.
                        with self.lock:
                            latest, snap = self.latest, self.snapshot

                        # ------------------------------------------------
                        # 8.2.1 Envoi d'un instantané de la caméra
                        # ------------------------------------------------

                        # Envoie l'instantané si :
                        # - une image existe ;
                        # - son identifiant n'a pas déjà été envoyé ;
                        # - elle a moins de 10 secondes.
                        if (
                            snap
                            and snap[0] != self.sent_snapshot_id
                            and now - snap[1] < 10
                        ):

                            self.firebase.put(
                                'familyguard/camera/frame',
                                {
                                    # Identifiant unique de l'image.
                                    'id': snap[0],

                                    # Encode les octets JPEG en Base64 pour
                                    # pouvoir les stocker dans une valeur JSON.
                                    'jpeg_base64': base64.b64encode(
                                        snap[2]
                                    ).decode('ascii'),

                                    # Demande à Firebase d'insérer son horodatage
                                    # serveur au moment de l'écriture.
                                    'timestamp_ms': {
                                        '.sv': 'timestamp'
                                    }
                                }
                            )

                            # Mémorise l'identifiant uniquement après
                            # le retour réussi de l'opération put().
                            self.sent_snapshot_id = snap[0]

                        # ------------------------------------------------
                        # 8.2.2 Envoi du dernier résultat de reconnaissance
                        # ------------------------------------------------

                        # Envoie le résultat si :
                        # - un résultat existe ;
                        # - son identifiant est différent du dernier envoyé ;
                        # - il a moins de 5 secondes.
                        if (
                            latest
                            and latest[0] != sent_result
                            and time.monotonic() - latest[1] < 5
                        ):

                            self.firebase.put(
                                'familyguard/camera/latest',
                                {
                                    # Identifiant unique du résultat.
                                    'id': latest[0],

                                    # Horodatage généré par le serveur Firebase.
                                    'timestamp_ms': {
                                        '.sv': 'timestamp'
                                    },

                                    # Liste des personnes détectées et reconnues.
                                    'people': latest[2],

                                    # Scores de confiance des détections.
                                    'confidence': latest[3],

                                    # Temps de traitement de l'IA en millisecondes.
                                    'inference_ms': latest[4],

                                    # Associe le résultat à l'identifiant
                                    # du dernier instantané envoyé, s'il existe.
                                    'frame_id': self.sent_snapshot_id or ''
                                }
                            )

                            # Mémorise le résultat comme envoyé.
                            sent_result = latest[0]

                        # Programme le prochain cycle d'envoi.
                        next_result = (
                            time.monotonic() + self.result_interval
                        )

                    # Petite attente entre les cycles pour éviter
                    # une boucle qui consommerait inutilement le processeur.
                    # L'attente peut être interrompue par stop.set().
                    self.stop.wait(0.15)

                except Exception as exc:
                    # Une erreur de synchronisation est affichée dans la console.
                    # Le type et le message de l'exception sont conservés
                    # pour faciliter le diagnostic.
                    print(
                        f'Firebase sync error: {type(exc).__name__}: {exc}',
                        flush=True
                    )

                    # Attend trois secondes avant de réessayer.
                    # L'événement stop peut également interrompre cette attente.
                    self.stop.wait(3)

        # --------------------------------------------------------
        # 8.3 Fermeture garantie du client Firebase
        # --------------------------------------------------------

        finally:
            # Ferme la session HTTP même si la boucle s'arrête à cause
            # d'une demande d'arrêt ou d'une exception.
            self.firebase.close()


# ============================================================
# FIN DU MODULE DE SYNCHRONISATION PICOUD
# ============================================================
