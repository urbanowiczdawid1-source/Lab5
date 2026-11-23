import time
import math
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
# 3. Konfiguracja MediaPipe
# ---------------------------------------------------------

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

ostatni_opis = None  # wypisujemy tylko gdy coś się zmieni


def print_result(result, output_image, timestamp_ms):
    global ostatni_opis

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
# 4. Uruchomienie Gesture Recognizer
# ---------------------------------------------------------

with GestureRecognizer.create_from_options(options) as recognizer:

    print("Rozpoznawanie gestow uruchomione.")
    print("Ctrl+C aby zakonczyc.")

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

            # Rozpoznanie gestu
            recognizer.recognize_async(
                mp_image,
                timestamp_ms
            )

    except KeyboardInterrupt:

        print("\nKoniec programu.")

# ---------------------------------------------------------
# 5. Zatrzymanie kamery
# ---------------------------------------------------------

picam2.stop()