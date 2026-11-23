import time
import math
import cv2
import numpy as np
import mediapipe as mp
from picamera2 import Picamera2
from libcamera import Transform

# ---------------------------------------------------------
# 1. Konfiguracja kamery
# ---------------------------------------------------------
# Jeśli kamera jest zamontowana do góry nogami (w Części 1 używaliśmy
# --vflip --hflip), obracamy obraz o 180 stopni. Inaczej MediaPipe
# pomyli np. "kciuk w górę" z "kciuk w dół".
# Jeśli obraz z Twojej kamery NIE jest odwrócony -> ustaw False.
OBROT_180 = True

picam2 = Picamera2()

config = picam2.create_preview_configuration(
    main={
        "size": (640, 480),
        # UWAGA: w Picamera2 "RGB888" daje piksele w kolejności B,G,R,
        # a "BGR888" daje R,G,B. MediaPipe potrzebuje R,G,B -> "BGR888".
        "format": "BGR888"
    },
    transform=Transform(hflip=OBROT_180, vflip=OBROT_180)
)

picam2.configure(config)
picam2.start()
time.sleep(1)

# ---------------------------------------------------------
# 2. Liczenie wyprostowanych palców (Zadanie 4.1)
# ---------------------------------------------------------
# Punkty dłoni: 0 nadgarstek, kciuk 1-4, wskazujący 5-8,
# środkowy 9-12, serdeczny 13-16, mały 17-20.
# (czubek, staw PIP) dla 4 palców:
PALCE = [(8, 6), (12, 10), (16, 14), (20, 18)]


def odl(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def policz_palce(hand):
    """
    Palec jest wyprostowany, gdy jego czubek jest dalej od nadgarstka
    niż staw PIP. Kciuk jest wyprostowany, gdy jego czubek (4) jest
    dalej od podstawy małego palca (17) niż staw IP kciuka (3).
    Oba testy nie zależą od obrotu dłoni.
    """
    nadgarstek = hand[0]
    liczba = 0
    for tip, pip in PALCE:
        if odl(hand[tip], nadgarstek) > odl(hand[pip], nadgarstek):
            liczba += 1
    if odl(hand[4], hand[17]) > odl(hand[3], hand[17]):
        liczba += 1
    return liczba


# ---------------------------------------------------------
# 3. Rysowanie w oknie podglądu
# ---------------------------------------------------------
# Połączenia między punktami dłoni (szkielet)
POLACZENIA = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # kciuk
    (0, 5), (5, 6), (6, 7), (7, 8),          # wskazujący
    (5, 9), (9, 10), (10, 11), (11, 12),     # środkowy
    (9, 13), (13, 14), (14, 15), (15, 16),   # serdeczny
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # mały + dłoń
]


def rysuj(frame_bgr, result):
    """Rysuje szkielet dłoni, gest i liczbę palców na klatce (BGR)."""
    h, w = frame_bgr.shape[:2]

    if result is None or not result.hand_landmarks:
        cv2.putText(frame_bgr, "Brak dloni", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return

    suma = 0
    for i, hand in enumerate(result.hand_landmarks):
        # współrzędne znormalizowane 0..1 -> piksele
        pkt = [(int(lm.x * w), int(lm.y * h)) for lm in hand]

        for a, b in POLACZENIA:
            cv2.line(frame_bgr, pkt[a], pkt[b], (255, 255, 255), 2)
        for j, p in enumerate(pkt):
            kolor = (0, 0, 255) if j in (4, 8, 12, 16, 20) else (0, 255, 0)
            cv2.circle(frame_bgr, p, 4, kolor, -1)

        palce = policz_palce(hand)
        suma += palce

        if result.gestures and result.gestures[i]:
            g = result.gestures[i][0]
            gest = f"{g.category_name} {g.score:.2f}"
        else:
            gest = "-"

        # podpis przy nadgarstku
        x, y = pkt[0]
        y = min(y + 25, h - 30)
        cv2.putText(frame_bgr, f"Palce: {palce}", (x - 40, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(frame_bgr, gest, (x - 40, y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.putText(frame_bgr, f"Razem palcow: {suma}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)


# ---------------------------------------------------------
# 4. Konfiguracja MediaPipe
# ---------------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

ostatni_opis = None     # wypisujemy w konsoli tylko gdy coś się zmieni
ostatni_wynik = None    # ostatni wynik - rysowany w oknie podglądu


def print_result(result, output_image, timestamp_ms):
    global ostatni_opis, ostatni_wynik
    ostatni_wynik = result

    if not result.hand_landmarks:
        opis = "Brak dloni w kadrze"
    else:
        czesci = []
        suma = 0
        for i, hand in enumerate(result.hand_landmarks):
            palce = policz_palce(hand)
            suma += palce

            strona = result.handedness[i][0].category_name if result.handedness else "?"
            if result.gestures and result.gestures[i]:
                g = result.gestures[i][0]
                gest = f"{g.category_name} ({g.score:.2f})"
            else:
                gest = "-"
            czesci.append(f"[{strona}] palce: {palce}, gest: {gest}")

        opis = " | ".join(czesci)
        if len(result.hand_landmarks) > 1:
            opis += f" | RAZEM palcow: {suma}"

    if opis != ostatni_opis:
        print(opis)
        ostatni_opis = opis


options = GestureRecognizerOptions(

    base_options=BaseOptions(
        model_asset_path="gesture_recognizer.task"
    ),

    running_mode=VisionRunningMode.LIVE_STREAM,

    num_hands=2,

    # Nieco niższe progi -> pewniejsze wykrywanie przy słabym świetle
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.4,

    result_callback=print_result,
)

# ---------------------------------------------------------
# 5. Uruchomienie Gesture Recognizer
# ---------------------------------------------------------

with GestureRecognizer.create_from_options(options) as recognizer:

    print("Rozpoznawanie gestow uruchomione.")
    print("Klawisz 'q' w oknie podgladu lub Ctrl+C aby zakonczyc.")

    ostatni_ts = 0

    try:

        while True:

            # Pobranie klatki z kamery (już w kolejności RGB)
            rgb_frame = picam2.capture_array()

            # MediaPipe wymaga ciągłej tablicy uint8 z 3 kanałami
            rgb_frame = np.ascontiguousarray(rgb_frame[:, :, :3])

            # Konwersja numpy -> MediaPipe Image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Timestamp musi ROSNĄĆ z każdą klatką (wymóg LIVE_STREAM)
            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= ostatni_ts:
                timestamp_ms = ostatni_ts + 1
            ostatni_ts = timestamp_ms

            # Rozpoznanie gestu (wynik przyjdzie do print_result)
            recognizer.recognize_async(
                mp_image,
                timestamp_ms
            )

            # Okno podglądu: OpenCV wyświetla obraz w kolejności BGR
            podglad = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
            rysuj(podglad, ostatni_wynik)
            cv2.imshow("Podglad - gesty MediaPipe", podglad)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\nKoniec programu.")
                break

    except KeyboardInterrupt:

        print("\nKoniec programu.")

# ---------------------------------------------------------
# 6. Zatrzymanie kamery i zamknięcie okna
# ---------------------------------------------------------

picam2.stop()
cv2.destroyAllWindows()