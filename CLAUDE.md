# Consignes pour un agent

- **Installer :** `bash installer.sh` enchaîne tout ; sinon suivre `INSTALL.md` étape par étape. Chaque étape a une vérification : ne passer à la suivante
  que si elle est bonne. La dernière étape (`outils/verifier.py`) doit afficher « installation vérifiée ».
- **Ne pas modifier** `configs/policy_agent.md` (le modèle a été entraîné avec cette consigne), ni l'index ou la
  base téléchargés.
- **Sécurité :** le site écoute sur 127.0.0.1 par défaut. Ne pas l'ouvrir au réseau sans mot de passe
  (`--definir-acces`, voir INSTALL.md étape 8) ni sans l'accord de la personne responsable. Pas de vraies questions
  de patients sans hébergement certifié pour les données de santé.
- **Tâches longues** (téléchargements de 80 Go, chargement du modèle) : les lancer détachées (`setsid nohup`) et
  suivre leur journal.
- **Langue :** les textes du projet sont en français.
- **Ce que fait chaque fichier :** voir `README.md`.
