import serial
import numpy as np
import os
import time
from scipy.stats import pearsonr


# PARAMÈTRES

PORT = "COM3"
VITESSE_SERIE = 115200
NOMBRE_POINTS = 500
FICHIER_REFERENCES = "ref.npy"


CHIFFRES_VALIDES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]



# FONCTIONS

def correlation_pearson(signal_test, signal_reference):
    
    rho, _ = pearsonr(signal_test, signal_reference)

    return rho


def ajouter_un_exemple(references_brutes, chiffre, signal_brut):
    references_brutes[chiffre].append(signal_brut.tolist())
    moyenne = np.mean(references_brutes[chiffre], axis=0)
    return moyenne


def sauvegarder_donnees(references_brutes):
    np.save(FICHIER_REFERENCES, references_brutes)
    print("Références sauvegardées dans le fichier npy\n")


def charger_ou_initialiser():
    if os.path.exists(FICHIER_REFERENCES):
        references_brutes = np.load(FICHIER_REFERENCES, allow_pickle=True).item()
        print(" Références chargées depuis le fichier :")
        for chiffre, exemples in references_brutes.items():
            print(f"   Chiffre {chiffre} : {len(exemples)} exemple(s)")
    else:
        references_brutes = {chiffre: [] for chiffre in CHIFFRES_VALIDES}
        print(" Démarrage sans références — phase d'apprentissage active")
    return references_brutes


def lire_signal_depuis_arduino(connexion_serie):
    signal = []
    en_enregistrement = False
    while True:
        try:
         
            ligne = connexion_serie.readline().decode('utf-8', errors='ignore').strip()
        except Exception:
            
            continue

        if ligne == "START":
            signal = []
            en_enregistrement = True
        elif ligne == "END":
            return np.array(signal)
        elif en_enregistrement:
            try:
                signal.append(float(ligne))
            except ValueError:
                pass



# INITIALISATION DU SYSTÈME

references_brutes = charger_ou_initialiser()

references_moyennes = {chiffre: np.mean(references_brutes[chiffre], axis=0)
                       for chiffre in references_brutes if len(references_brutes[chiffre]) > 0}


arduino = serial.Serial(PORT, VITESSE_SERIE, timeout=2)
print(" Initialisation de la connexion avec l'Arduino...")
time.sleep(2) 
arduino.reset_input_buffer()  
print(" En attente d'un appui...\n")


# BOUCLE PRINCIPALE
while True:
    signal_brut = lire_signal_depuis_arduino(arduino)

    if len(signal_brut) != NOMBRE_POINTS:
        print(" Signal incorrect :", len(signal_brut))
        continue

    chiffres_connus = [chiffre for chiffre in CHIFFRES_VALIDES if chiffre in references_moyennes]

    if len(chiffres_connus) == 0:
        print(" Aucune référence connue — ce signal sera le premier exemple.")
        print(f"Quel chiffre est-ce ? {CHIFFRES_VALIDES}")
        print("( Options disponibles : 'reset' pour tout effacer, 'pb' pour ignorer cet impact, 'stop' pour quitter)")
        reponse = input(">>> ").strip().lower()

        if reponse == "pb":
            print(" [PB] Impact volontairement ignoré. Aucun enregistrement effectué.")
            print(" En attente du prochain appui...\n")
            continue

        if reponse == "reset":
            references_brutes = {chiffre: [] for chiffre in CHIFFRES_VALIDES}
            references_moyennes.clear()
            aut_sauvegarde = sauvegarder_donnees(references_brutes)
            print(" [RESET] Toutes les données ont été effacées ! Réapprentissage total.")
            continue

        if reponse == "stop":
            print("\n Arrêt du programme demandé.")
            sauvegarder_donnees(references_brutes)
            arduino.close()
            break

        if reponse in CHIFFRES_VALIDES:
            references_moyennes[reponse] = ajouter_un_exemple(references_brutes, reponse, signal_brut)
            sauvegarder_donnees(references_brutes)
            print(f" Premier exemple pour le chiffre {reponse} enregistré !")
        else:
            print(" Commande ou chiffre non reconnu, appui ignoré")
        print("⏳ En attente du prochain appui...\n")
        continue

   
    scores = {chiffre: correlation_pearson(signal_brut, references_moyennes[chiffre]) for chiffre in
              chiffres_connus}
    chiffre_predit = max(scores, key=scores.get)
    score_maximal = scores[chiffre_predit]

    print("Scores (Pearson) :", {cle: f"{valeur:.3f}" for cle, valeur in scores.items()})

    chiffres_sans_reference = [chiffre for chiffre in CHIFFRES_VALIDES if chiffre not in references_moyennes]
    if chiffres_sans_reference:
        print(f"   Pas encore de référence pour : {chiffres_sans_reference}")

    # Affichage de la prédiction sans vérification du seuil de confiance
    print(f" Je pense que c'est le chiffre : {chiffre_predit}  (score = {score_maximal:.3f})")

    print(f"Quel chiffre était-ce vraiment ? {CHIFFRES_VALIDES}")
    print("(Entrée pour confirmer, chiffre pour corriger, 'pb' pour annuler, 'liste', 'reset', 'stop')")
    reponse = input(">>> ").strip().lower()

    
    if reponse == "pb":
        print(" [PB] Impact marqué comme défectueux. Cet appui a été ignoré.")
        print(" En attente du prochain appui...\n")
        continue

  
    if reponse == "reset":
        references_brutes = {chiffre: [] for chiffre in CHIFFRES_VALIDES}
        references_moyennes.clear()
        sauvegarder_donnees(references_brutes)
        print("[RESET] Toutes les données ont été effacées ! Réapprentissage total.")
        print(" En attente du prochain appui...\n")
        continue

    if reponse == "liste":
        print("\n Références actuelles (valeurs brutes moyennes) :")
        for chiffre in CHIFFRES_VALIDES:
            if references_brutes[chiffre]:
                moyenne_entiere = np.mean(references_brutes[chiffre], axis=0).astype(int).tolist()
                print(f"\n  CHIFFRE {chiffre} ({len(references_brutes[chiffre])} exemple(s)) :")
                print(f"  {moyenne_entiere}")
            else:
                print(f"\n  CHIFFRE {chiffre} : aucun exemple")
        print()
        continue

    
    if reponse == "stop":
        print("\n Arrêt du programme.")
        print("\n Récapitulatif des listes enregistrées :")
        for chiffre in CHIFFRES_VALIDES:
            print(f"  CHIFFRE {chiffre} : {len(references_brutes[chiffre])} exemple(s)")
        sauvegarder_donnees(references_brutes)
        arduino.close()
        break

   
    if reponse == "":
        vrai_chiffre = chiffre_predit
        print(f" Confirmé : {vrai_chiffre}")
    elif reponse in CHIFFRES_VALIDES:
        vrai_chiffre = reponse
        if vrai_chiffre != chiffre_predit:
            print(f" Correction : c'était le chiffre {vrai_chiffre}")
        else:
            print(f" Confirmé : {vrai_chiffre}")
    else:
        print(" Choix ou commande non reconnue, appui ignoré")
        continue

    
    references_moyennes[vrai_chiffre] = ajouter_un_exemple(references_brutes, vrai_chiffre, signal_brut)
    sauvegarder_donnees(references_brutes)
    print(" Fichier sauvegardé :", os.path.abspath(FICHIER_REFERENCES))
    print(" En attente du prochain appui...\n")