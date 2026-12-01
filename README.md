# BiBaZu Part Scanner

Der Scanner nimmt gezielte, verlustfreie Farbbilder von Bauteilen mit der IDS U3-328xCP-C auf. ChArUco-Ecken und kalibrierte Kameraposen liefern die metrische Referenz für die spätere 3D-Rekonstruktion.

## Druckvorlage

[A3-PDF](assets/board-a3.pdf) · [PNG-Vorschau](assets/board-a3.png) · [Targetdefinition](assets/board-a3.json)

1. Das PDF **A3 quer bei 100 % / tatsächlicher Größe** auf mattem Papier drucken.
2. Die horizontale und vertikale 100-mm-Strecke nachmessen. Bei einer Abweichung die Druckskalierung korrigieren.
3. Den Ausdruck plan auf einer starren, ebenen Unterlage befestigen.

Das Muster besteht aus 45 × 29 Feldern von je 8 mm. Die 6-mm-Marker verwenden `DICT_6X6_1000` mit IDs 0–651. Die gesamte Platte darf über den Bildrand hinausragen. Rund um das Bauteil sollten nach Möglichkeit drei vollständige Feldreihen im Bild bleiben. Für ein 40-mm-Teil sind etwa 100 mm Bildbreite ein Ausgangspunkt, für eine Grundfläche von 100 × 80 mm etwa 170 mm. Bei flachen Blickwinkeln kann ein weiterer Ausschnitt helfen.

## Start unter Linux

Auf dem BiBaZu-Rechner sind Python mit OpenCV 4.10, PySide6 und Aravis 0.8 vorhanden. Aus dem Repository starten:

```bash
PYTHONPATH=src /usr/bin/python3 -m bibazu_part_scanner
```

Für die IDS benötigt der System-Python-Interpreter PyGObject und den Aravis-Typelib (`python3-gi`, `gir1.2-aravis-0.8`). Die IDS muss für den angemeldeten Benutzer zugänglich sein. Auf dem BiBaZu-Rechner ist dafür die vorhandene IDS-udev-Regel eingerichtet. Die Kamera direkt per USB 3 anschließen. Auf einem weiteren Linux-System kann eine Python-Umgebung mit `--system-site-packages` auf die systemweiten Aravis-Bindings zugreifen. `pip install -e .` in dieser Umgebung installiert die übrigen Anwendungsabhängigkeiten und den Befehl `bibazu-part-scanner`.

Die GUI lässt sich mit einem Bildordner ausprobieren. Die Dateiquelle bietet Vor- und Zurückblättern sowie dieselbe Erkennung und Sitzungsablage wie die Kamera.

```bash
PYTHONPATH=src /usr/bin/python3 -m bibazu_part_scanner --replay /pfad/zu/bildern
```

Mit systemweitem PyCairo (`python3-cairo`) lässt sich das Board erneut erzeugen.

```bash
PYTHONPATH=src /usr/bin/python3 -m bibazu_part_scanner board --output assets
```

## Kalibrieren und aufnehmen

1. Die IDS verbinden und Arbeitsabstand, Fokus und Blende am Objektiv einstellen. Mit der Fokuslupe prüfen, ob Bauteil und Board scharf sind. Die Optik anschließend fixieren.
2. Im Kalibriermodus mit dem leeren Board mindestens 15 geeignete Bilder bei Scan-Abstand aufnehmen. Die Platte im Bild verschieben und in mehrere Richtungen neigen. 20–30 Ansichten bieten Reserven. Die berechnete Kalibrierung lässt sich speichern und erneut laden. Eine Tracker-YAML kann übernommen werden, wenn Optik und Vollbildgeometrie zur Aufnahme passen. Bei geändertem Fokus neu kalibrieren.
3. Eine Sitzung und eine Bauteillage anlegen. Kamera um das ruhende Teil versetzen und aus verschiedenen Höhen überlappende Einzelbilder aufnehmen. Rund 20–40 Bilder pro Lage sind ein Ausgangspunkt. Jede wichtige Fläche sollte in mehreren benachbarten Ansichten sichtbar sein.
4. Nach jedem Wenden eine neue Lage anlegen. Erneut auch Seitenflächen aufnehmen, die schon in einer anderen Lage sichtbar waren. Diese Überlappung hilft bei der späteren Registrierung.
5. Bauteilschärfe und Reflexionen in der Vorschau prüfen. Für glatte und glänzende Teile große, diffuse Lichtquellen einsetzen und die Beleuchtung innerhalb einer Lage konstant halten. Die Board-Erkennung bewertet die sichtbare Druckvorlage. Sie kann auch dann gut sein, wenn die Bauteiloberfläche für einen späteren Bildabgleich zu wenig Struktur zeigt.

## Sitzungsdaten

`session.json` enthält die Schemaversion, die Targetdefinition, die Kalibrierung, benannte Bauteillagen und die Bilddatensätze. `frames/` enthält unbeschnittene PNGs ohne Overlay. Die Bilddatensätze enthalten Kameraeinstellungen, Zeitstempel, erkannte ChArUco-IDs und Pixelkoordinaten sowie den Pose- und Prüfstatus. Verworfene Bilder bleiben im Datensatz markiert.

Die 4×4-Matrix `T_camera_from_board` bildet homogene Board-Koordinaten auf OpenCV-Kamerakoordinaten ab. Die Translation ist in Millimetern. Der Board-Ursprung liegt oben links im aktiven Muster, X zeigt nach rechts, Y nach unten und Z in die Platte. Ohne gültige Pose steht `null` im Matrixfeld. Nach einem Wenden hat das Bauteil eine andere Lage relativ zum Board. Die Registrierung zwischen diesen Gruppen erfolgt bei der späteren Rekonstruktion.

## Tests

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=src /usr/bin/python3 -m pytest
```
