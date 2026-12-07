"""
Client REST léger et authentifié pour Firebase Realtime Database.

Ce module fournit :
- le chargement et la validation de la configuration Firebase ;
- l'authentification par e-mail et mot de passe ;
- le renouvellement automatique des jetons d'accès ;
- les opérations de lecture (GET) et d'écriture (PUT) dans la base RTDB.

Une instance de Firebase est prévue pour chaque worker afin que
chaque worker dispose de sa propre session HTTP et de ses propres jetons.
"""

# ============================================================
# 1. IMPORTATION DES BIBLIOTHÈQUES
# ============================================================

import json
import time
from pathlib import Path
from urllib.parse import urlparse

# Bibliothèque utilisée pour effectuer les requêtes HTTP vers Firebase.
import requests


# ============================================================
# 2. EXCEPTION PERSONNALISÉE
# ============================================================

class FirebaseError(RuntimeError):
    """
    Exception spécifique aux erreurs de configuration,
    d'authentification, de communication ou de réponse Firebase.
    """
    pass


# ============================================================
# 3. CHARGEMENT ET VALIDATION DE LA CONFIGURATION
# ============================================================

def load_config(path=None):
    """
    Charge la configuration Firebase depuis un fichier JSON.

    Si aucun chemin n'est fourni, le fichier firebase_config.json
    est recherché dans le même répertoire que ce module.

    Les champs obligatoires sont :
        database_url : URL racine de Firebase Realtime Database ;
        api_key      : clé API du projet Firebase ;
        email        : adresse e-mail du compte Firebase ;
        password     : mot de passe de ce compte.

    L'URL est vérifiée afin de s'assurer qu'il s'agit bien de
    l'URL HTTPS racine d'une base Realtime Database Firebase.

    Retourne :
        Le dictionnaire de configuration validé.

    Lève :
        FirebaseError si un champ est manquant ou si l'URL est invalide.
    """

    # Construit le chemin par défaut à côté du fichier Python.
    # Si l'appelant fournit un chemin, celui-ci est utilisé à la place.
    path = Path(path or Path(__file__).with_name('firebase_config.json'))

    # utf-8-sig permet également de lire un éventuel BOM UTF-8
    # présent au début du fichier JSON.
    with path.open(encoding='utf-8-sig') as f:
        cfg = json.load(f)

    # Vérifie la présence des quatre paramètres indispensables.
    # Les valeurs doivent être des chaînes non vides et ne doivent
    # pas contenir le préfixe de remplacement utilisé dans le modèle
    # de configuration.
    for key in ('database_url', 'api_key', 'email', 'password'):
        if (
            not isinstance(cfg.get(key), str)
            or not cfg[key].strip()
            or cfg[key].startswith('REPLACE_')
        ):
            raise FirebaseError(f'Fill in {key} in {path.name}')

    # Analyse l'URL de la base pour contrôler séparément
    # son protocole, son nom d'hôte et ses autres composants.
    url = urlparse(cfg['database_url'])

    # Accepte uniquement une URL HTTPS correspondant à la racine
    # d'une base Firebase Realtime Database.
    # Les chemins, paramètres, fragments et informations d'identification
    # intégrés à l'URL ne sont pas autorisés.
    if (
        url.scheme != 'https'
        or not url.hostname
        or not url.hostname.endswith(('.firebaseio.com', '.firebasedatabase.app'))
        or url.path not in ('', '/')
        or url.query
        or url.fragment
        or url.username
        or url.password
        or url.port
    ):
        raise FirebaseError(
            'database_url must be the HTTPS Realtime Database root URL'
        )

    # Supprime le slash final pour construire ensuite les URL
    # des chemins de la base de manière uniforme.
    cfg['database_url'] = cfg['database_url'].rstrip('/')

    return cfg


# ============================================================
# 4. CLIENT FIREBASE REALTIME DATABASE
# ============================================================

class Firebase:
    """
    Client REST Firebase utilisant une session HTTP persistante.

    Chaque instance conserve :
        cfg           : configuration Firebase ;
        session       : session HTTP requests ;
        token         : jeton d'identification Firebase courant ;
        refresh_token : jeton utilisé pour renouveler le jeton courant ;
        expiry        : instant monotone auquel le jeton sera considéré expiré.

    Les méthodes publiques get() et put() permettent respectivement
    de lire et d'écrire des données dans Firebase Realtime Database.
    """

    def __init__(self, cfg):
        """
        Initialise le client avec une configuration déjà validée.

        La session requests est réutilisée pour éviter de recréer
        une connexion HTTP à chaque opération.
        """

        self.cfg = cfg
        self.session = requests.Session()

        # Les jetons sont initialement absents.
        # Ils seront obtenus lors de la première requête nécessitant
        # un accès authentifié à Firebase.
        self.token = None
        self.refresh_token = None

        # Instant d'expiration du jeton, mesuré avec l'horloge monotone.
        self.expiry = 0

    # --------------------------------------------------------
    # 4.1 Fermeture de la session HTTP
    # --------------------------------------------------------

    def close(self):
        """
        Ferme proprement la session HTTP requests.

        À appeler lorsque le worker ou le programme n'utilise
        plus cette instance du client Firebase.
        """
        self.session.close()

    # --------------------------------------------------------
    # 4.2 Exécution sécurisée d'une requête HTTP
    # --------------------------------------------------------

    def _request(self, method, url, **kwargs):
        """
        Envoie une requête HTTP avec des délais d'attente limités.

        Paramètres :
            method : méthode HTTP, par exemple POST, GET ou PUT ;
            url    : adresse du service à contacter ;
            kwargs : paramètres supplémentaires transmis à requests.

        Le délai d'attente est défini à :
            4 secondes pour la connexion ;
            6 secondes pour la réponse.

        Les exceptions réseau sont converties en FirebaseError.
        Le détail original de l'exception n'est pas affiché, car
        il pourrait contenir une URL ou des informations sensibles.
        """

        try:
            return self.session.request(
                method,
                url,
                timeout=(4, 6),
                **kwargs
            )

        except requests.RequestException as exc:
            # Ne pas journaliser le texte complet de l'erreur requests :
            # celui-ci pourrait inclure une URL contenant un identifiant
            # ou un jeton d'accès.
            raise FirebaseError(
                f'Network error: {type(exc).__name__}'
            ) from None

    # --------------------------------------------------------
    # 4.3 Vérification et décodage d'une réponse JSON
    # --------------------------------------------------------

    @staticmethod
    def _json(response, context):
        """
        Vérifie une réponse HTTP et renvoie son contenu JSON.

        Paramètres :
            response : réponse HTTP retournée par requests ;
            context  : description de l'opération pour faciliter
                       l'identification de l'erreur.

        Si la réponse HTTP indique un échec, la méthode tente
        de récupérer le code d'erreur Firebase.

        Seuls certains messages d'erreur connus et considérés
        comme sûrs sont ajoutés au message d'exception.
        """

        # Traite d'abord les réponses HTTP en erreur.
        if not response.ok:

            try:
                # Firebase peut retourner l'erreur sous forme
                # de chaîne ou de dictionnaire JSON.
                error = response.json().get('error', '')

                message = (
                    error.get('message', '')
                    if isinstance(error, dict)
                    else str(error)
                )

                # Liste blanche des codes d'erreur autorisés à être affichés.
                # Les autres messages ne sont pas exposés afin d'éviter
                # de divulguer des informations internes ou sensibles.
                safe = {
                    'INVALID_LOGIN_CREDENTIALS',
                    'EMAIL_NOT_FOUND',
                    'INVALID_PASSWORD',
                    'USER_DISABLED',
                    'OPERATION_NOT_ALLOWED',
                    'INVALID_REFRESH_TOKEN',
                    'TOKEN_EXPIRED',
                    'API_KEY_INVALID',
                    'Permission denied'
                }

                # Ajoute le détail uniquement si le message fait partie
                # de la liste des erreurs explicitement autorisées.
                hint = f' ({message})' if message in safe else ''

            except (ValueError, AttributeError):
                # La réponse d'erreur n'est pas un JSON exploitable.
                hint = ''

            raise FirebaseError(
                f'{context}: HTTP {response.status_code}{hint}'
            )

        # Pour une réponse réussie, retourne le JSON reçu.
        try:
            return response.json()

        except ValueError:
            # Signale qu'une réponse annoncée comme réussie
            # ne contient pas de JSON valide.
            raise FirebaseError(
                f'{context}: invalid JSON response'
            ) from None

    # --------------------------------------------------------
    # 4.4 Authentification initiale avec e-mail et mot de passe
    # --------------------------------------------------------

    def _sign_in(self):
        """
        Authentifie le compte auprès de Firebase Authentication.

        Utilise l'API signInWithPassword pour obtenir :
            idToken      : jeton d'accès utilisé pour les requêtes RTDB ;
            refreshToken : jeton permettant de renouveler l'accès ;
            expiresIn    : durée de validité du jeton en secondes.

        Le jeton est considéré comme expiré 60 secondes avant
        son expiration réelle afin de réduire le risque d'envoyer
        une requête avec un jeton arrivant à expiration.
        """

        # Envoie les identifiants au service Firebase Authentication.
        r = self._request(
            'POST',
            'https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword',
            params={'key': self.cfg['api_key']},
            json={
                'email': self.cfg['email'],
                'password': self.cfg['password'],
                'returnSecureToken': True
            }
        )

        # Vérifie la réponse et récupère les jetons.
        data = self._json(r, 'Firebase sign-in')

        self.token = data['idToken']
        self.refresh_token = data['refreshToken']

        # time.monotonic() est utilisé pour mesurer une durée
        # sans dépendre des changements de l'horloge système.
        self.expiry = (
            time.monotonic() + int(data['expiresIn']) - 60
        )

    # --------------------------------------------------------
    # 4.5 Vérification et renouvellement du jeton
    # --------------------------------------------------------

    def _ensure_token(self):
        """
        Garantit qu'un jeton d'accès valide est disponible.

        Ordre des opérations :
        1. Réutilise le jeton courant s'il n'a pas expiré.
        2. Sinon, tente de renouveler le jeton avec refresh_token.
        3. Si le renouvellement échoue, effectue une nouvelle connexion
           avec l'e-mail et le mot de passe configurés.

        Cette méthode est appelée avant chaque accès à la base.
        """

        # Le jeton actuel est encore valide : aucune authentification
        # supplémentaire n'est nécessaire.
        if self.token and time.monotonic() < self.expiry:
            return

        # Si un refresh token existe, tente de renouveler la session.
        if self.refresh_token:

            r = self._request(
                'POST',
                'https://securetoken.googleapis.com/v1/token',
                params={'key': self.cfg['api_key']},
                data={
                    'grant_type': 'refresh_token',
                    'refresh_token': self.refresh_token
                }
            )

            # Si le renouvellement a réussi, remplace les deux jetons
            # et recalcule leur date d'expiration.
            if r.ok:
                data = self._json(r, 'Firebase token refresh')

                self.token = data['id_token']
                self.refresh_token = data['refresh_token']

                self.expiry = (
                    time.monotonic() + int(data['expires_in']) - 60
                )

                return

            # Si le refresh token n'est plus accepté, l'efface
            # pour passer à une authentification complète.
            self.refresh_token = None

        # Aucun jeton utilisable : réalise une nouvelle connexion.
        self._sign_in()

    # --------------------------------------------------------
    # 4.6 Accès générique à Firebase Realtime Database
    # --------------------------------------------------------

    def _db(self, method, path, value=None):
        """
        Exécute une opération REST sur Firebase Realtime Database.

        Paramètres :
            method : méthode HTTP utilisée (GET ou PUT) ;
            path   : chemin de la donnée dans la base ;
            value  : valeur JSON à écrire pour une opération PUT.

        Le jeton Firebase est transmis comme paramètre d'authentification
        de la requête.

        Une réponse HTTP 401 déclenche une seule nouvelle tentative
        après expiration forcée du jeton local.
        """

        # Construit l'URL du nœud RTDB demandé.
        # Le suffixe .json est requis par l'API REST Firebase.
        url = (
            self.cfg['database_url']
            + '/'
            + path.strip('/')
            + '.json'
        )

        # Deux tentatives au maximum :
        # la première requête, puis éventuellement une reprise
        # après une réponse 401 (jeton non accepté).
        for attempt in range(2):

            # S'assure de disposer d'un jeton avant l'accès à la base.
            self._ensure_token()

            # Firebase RTDB accepte le jeton d'authentification
            # dans le paramètre de requête auth.
            params = {'auth': self.token}

            # Prépare les paramètres propres à la méthode HTTP.
            kwargs = {}

            if method == 'PUT':

                # Demande à Firebase de ne pas renvoyer la valeur
                # écrite dans la réponse. C'est utile notamment
                # pour éviter de retélécharger une image qui vient
                # d'être envoyée dans la base.
                params['print'] = 'silent'

                # requests sérialise automatiquement value en JSON.
                kwargs['json'] = value

            # Exécute la requête vers le chemin RTDB demandé.
            r = self._request(
                method,
                url,
                params=params,
                **kwargs
            )

            # Si Firebase refuse le jeton (HTTP 401) à la première
            # tentative, force son renouvellement puis recommence.
            if r.status_code == 401 and attempt == 0:
                self.expiry = 0
                continue

            # Avec print=silent, Firebase peut répondre HTTP 204
            # après une écriture réussie. Il n'y a alors aucun JSON
            # à décoder et la méthode retourne None.
            if method == 'PUT' and r.status_code == 204:
                return None

            # Vérifie la réponse HTTP et retourne son contenu JSON.
            return self._json(r, f'Firebase {method} {path}')

    # --------------------------------------------------------
    # 4.7 Lecture d'une donnée dans Firebase
    # --------------------------------------------------------

    def get(self, path):
        """
        Lit une valeur dans Firebase Realtime Database.

        Paramètre :
            path : chemin du nœud à lire.

        Retourne :
            La valeur JSON renvoyée par Firebase.
        """
        return self._db('GET', path)

    # --------------------------------------------------------
    # 4.8 Écriture ou remplacement d'une donnée dans Firebase
    # --------------------------------------------------------

    def put(self, path, value):
        """
        Écrit ou remplace une valeur dans Firebase Realtime Database.

        Paramètres :
            path  : chemin du nœud à modifier ;
            value : valeur Python sérialisable en JSON.

        Retourne :
            Généralement None lorsque l'écriture silencieuse
            est confirmée par une réponse HTTP 204.
        """
        return self._db('PUT', path, value)


# ============================================================
# FIN DU CLIENT FIREBASE
# ============================================================
