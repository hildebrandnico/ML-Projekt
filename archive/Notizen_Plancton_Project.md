# Notizen zum alten Keras-Notebook (Plancton_Project_keras_2024.ipynb)

## Ablauf des Notebooks

1. Laden von `X_plancton.npy` (124114 x 120000, uint8) und `y_plancton.npy` (124114, 25 Klassen), Reshape auf (N, 200, 200, 3).
2. Auswahl der 5 häufigsten Klassen: 20, 16, 6, 5, 23.
3. Undersampling auf 2500 Bilder pro Klasse, insgesamt 12500 Bilder.
4. Train/Test-Split 80/20 (10000 / 2500).
5. Normalisierung auf 0 bis 1, Labels auf 0 bis 4 umnummeriert, One-Hot-Encoding.
6. Modell 1: einfaches CNN (1 Conv-Layer), RMSprop, 10 Epochen, ca. 82 % Test-Accuracy.
7. Modell 2: CNN mit 3 Conv-Layern und Dropout, Adam, 20 Epochen, nur 2000 Trainingsbilder, ca. 85 % Validation-Accuracy.
8. Modell 3: Transfer Learning mit MobileNetV2 auf 224 x 224 (nie ausgeführt).
9. Auswertung mit Classification Report und Confusion Matrix.

## Übernehmen

- Ablauf: Laden, Klassenauswahl, Ausgleichen, Split, Normalisierung, dann einfaches CNN, tieferes CNN, Transfer Learning.
- Beschränkung auf die 5 häufigsten Klassen (falls die Aufgabenstellung das erlaubt).
- Ausgleichen der Klassen (Klasse 20 ist rund 30-mal so groß wie Klasse 5).
- Umnummerieren der Labels auf 0 bis 4, einfacher mit `np.unique(y, return_inverse=True)`.
- Auswertung mit Classification Report und Confusion Matrix, nicht nur Accuracy.

## Fehler im Notebook

- Transfer Learning: `img.astype('uint8')` wird auf bereits durch 255 geteilte Bilder angewendet. Die Werte werden dabei zu 0 oder 1, die Bilder sind praktisch schwarz. Außerdem fehlt `preprocess_input` von MobileNetV2, und `Adam(lr=...)` funktioniert in Keras 3 nicht mehr (`learning_rate=` verwenden).
- Modell 1 nutzt das Testset als `validation_data`. Damit ist der Test nicht mehr unabhängig.
- Die Modelle sind nicht vergleichbar: Modell 1 wird auf 10000 Bildern trainiert und auf dem Testset bewertet, Modell 2 und 3 auf 2000 Bildern und auf einem Teil der Trainingsdaten.
- `np.random.choice` ohne Seed, die Ergebnisse sind nicht reproduzierbar.
- Modell 1: `Flatten` nach nur einem Conv-Layer ergibt ca. 313000 Werte, der folgende Dense-Layer hat ca. 20 Mio. Parameter. Das neigt zu Overfitting.
- Hoher Speicherverbrauch: Die vollen 14 GB werden geladen und mehrfach kopiert, die Top-5-Daten (ca. 13 GB) werden zusätzlich gespeichert.

## Verbesserungen für das eigene Projekt

- Indizes der gewünschten Bilder zuerst über `y` bestimmen, dann nur diese Bilder aus `X` laden (`np.load(..., mmap_mode='r')`).
- Bilder verkleinern (z. B. 64 x 64 oder 128 x 128), um Speicher und Trainingszeit zu sparen.
- Seed setzen, z. B. `rng = np.random.default_rng(42)`.
- Aufteilung in Train, Validation und Test. Das Testset wird nur einmal am Ende verwendet.
- Alle Modelle auf denselben Daten trainieren und auf demselben Testset bewerten.
- Data Augmentation mit Drehen und Spiegeln (`RandomFlip`, `RandomRotation`), da Plankton keine feste Ausrichtung hat.
- Alternativ zum Undersampling: alle Bilder behalten und `class_weight` in `model.fit` verwenden.
- `EarlyStopping` statt fester Epochenzahl, kleinere Batch-Größe (32 oder 64).
- Mehr Conv- und Pooling-Layer oder `GlobalAveragePooling2D` statt eines großen `Flatten`.
- Lernkurven aus `history.history` nach dem Training plotten.
- In der Auswertung die echten Klassennummern anzeigen (`target_names`), Confusion Matrix als Grafik darstellen.
- Unbenutzte Imports und die `ssl`-Zeile entfernen.
