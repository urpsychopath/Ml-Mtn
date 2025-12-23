import csv
from pathlib import Path

IN_FILE = Path("training_data_mtn_complet.csv")
OUT_FILE = Path("training_data_mtn_complet_fixed.csv")

# Essaie d'abord UTF-8, sinon latin1
def open_text(path: Path):
    for enc in ("utf-8", "utf-8-sig", "latin1"):
        try:
            return path.open("r", encoding=enc, newline=""), enc
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("Impossible de détecter l'encodage du fichier")

fin, enc = open_text(IN_FILE)
print("Encodage détecté:", enc)

with fin:
    with OUT_FILE.open("w", encoding="utf-8", newline="") as fout:
        writer = csv.writer(
            fout,
            delimiter=";",                # séparateur sûr
            quotechar='"',
            quoting=csv.QUOTE_ALL,        # met des guillemets partout (safe)
            lineterminator="\n"
        )

        fixed = 0
        skipped = 0

        for i, raw_line in enumerate(fin, start=1):
            line = raw_line.strip()
            if not line:
                continue

            # CAS 1: format "texte,label" mais texte contient des virgules
            # => on récupère le dernier champ après la dernière virgule
            if "," in line:
                text, label = line.rsplit(",", 1)
                text = text.strip()
                label = label.strip()

                # Petit nettoyage des espaces et retours
                text = text.replace("\t", " ").replace("\r", " ").replace("\n", " ")
                label = label.replace("\t", " ").strip()

                # Écrit en 2 colonnes (texte;label)
                writer.writerow([text, label])
                fixed += 1
            else:
                # Ligne étrange (pas de virgule du tout)
                skipped += 1

        print(f"✅ Lignes réparées: {fixed}")
        print(f"⚠️ Lignes ignorées: {skipped}")
        print("➡️ Nouveau fichier:", OUT_FILE.name)
